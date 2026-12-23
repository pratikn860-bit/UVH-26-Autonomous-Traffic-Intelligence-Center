"""
dashboard/server.py
===================
Runtime orchestrator and FastAPI entrypoint for the UVH-26 dashboard.

Importing `dashboard.server:app` prepares the FastAPI lifespan without
auto-starting the four-road video/inference pipeline; analysis starts
explicitly via `POST /api/start` (START ANALYSIS) and stops cleanly via
`POST /api/stop` (STOP ANALYSIS) or server shutdown.
"""

from contextlib import asynccontextmanager
import logging
import os
import sys
import threading
import time
from typing import Optional

import cv2
import uvicorn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from control.clock import RealtimeClock
from control.decision_store import DecisionStore
from control.main_loop import control_loop
from control.signal_state_machine import SignalStateMachine
from control.video_pipeline import VideoPipeline
from dashboard.api import (
    app,
    clear_jpeg_cache,
    get_active_sources_snapshot,
    get_runtime_stopped_epoch,
    inject_dependencies,
    is_runtime_stopped,
    register_runtime_controller,
    set_application_mode,
    set_runtime_status,
)
from system_health.health_monitor import HealthMonitor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_TRAFFIC_ONNX = os.path.join(ROOT_DIR, "weights", "YOLOv11-S", "UVH-26-MV-YOLOv11-S.onnx")
_EMERGENCY_ONNX = os.path.join(ROOT_DIR, "weights", "emergency", "best.onnx")
_MODELS_YAML = os.path.join(ROOT_DIR, "configs", "models.yaml")
_ROADS_YAML = os.path.join(ROOT_DIR, "configs", "roads.yaml")


class MockDetector:
    """Lightweight fallback detector when running in explicit MOCK mode."""

    def detect(self, frame, **kwargs):
        time.sleep(0.01)
        return []


def _auto_detect_mode(requested_mode: str) -> str:
    """Upgrade MOCK_ONLY to PRODUCTION automatically when ONNX weights exist."""
    if requested_mode in ("PRODUCTION", "MOCK"):
        return requested_mode
    if os.path.isfile(_TRAFFIC_ONNX) and os.path.isfile(_EMERGENCY_ONNX):
        logger.info(
            "Auto-upgrading UVH_MODE from %s → PRODUCTION (ONNX weights verified)",
            requested_mode,
        )
        return "PRODUCTION"
    return requested_mode


def resolve_application_mode(requested_mode: Optional[str] = None) -> str:
    """Resolve human-readable application mode (never UNDEFINED)."""
    explicit = os.environ.get("UVH_APP_MODE", "").strip().upper()
    if explicit:
        return explicit
    effective = _auto_detect_mode((requested_mode or os.environ.get("UVH_MODE", "MOCK_ONLY")).upper())
    if effective in ("MOCK", "MOCK_ONLY", "DEMO"):
        return "DEMO"
    return "PROTOTYPE"


def _resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(ROOT_DIR, path)


def _validate_video_sources(sources: dict) -> dict:
    """Verify all four configured video sources exist and decode at least one frame."""
    resolved = {}
    for rid in (1, 2, 3, 4):
        src = sources.get(rid)
        if not src or not src.get("path"):
            raise FileNotFoundError(f"Road {rid} video source is not configured.")
        full_path = _resolve_path(src["path"])
        if not os.path.isfile(full_path):
            raise FileNotFoundError(f"Road {rid} video file not found: {full_path}")
        cap = cv2.VideoCapture(full_path)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Road {rid} video could not be opened by OpenCV: {full_path}")
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None or frame.size == 0:
            raise RuntimeError(f"Road {rid} video failed to decode initial frame: {full_path}")
        resolved[rid] = full_path
    return resolved


class DashboardRuntime:
    """Manages idle initialization, idempotent start/stop, and clean shutdown."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.clock: Optional[RealtimeClock] = None
        self.health_monitor: Optional[HealthMonitor] = None
        self.decision_store: Optional[DecisionStore] = None
        self.signal_controller: Optional[SignalStateMachine] = None
        self.pipeline: Optional[VideoPipeline] = None
        self.control_thread: Optional[threading.Thread] = None
        self.analytics_logger = None
        self._detector = None
        self._detector_mode: Optional[str] = None
        self._stop_event = threading.Event()
        self.db_path: Optional[str] = os.environ.get(
            "DB_PATH", os.path.join(ROOT_DIR, os.environ.get("DATA_DIR", "data"), "analytics.db")
        )

    def initialize_idle(self) -> None:
        """Prepare dashboard-level services in STOPPED state without starting inference."""
        import dashboard.api as api_mod

        if "pytest" not in sys.modules and os.environ.get("UVH_DISABLE_AUTH"):
            logger.error(
                "[Security] Ignoring forbidden UVH_DISABLE_AUTH outside pytest execution; authentication remains enforced."
            )
            os.environ.pop("UVH_DISABLE_AUTH", None)

        with self._lock:
            set_application_mode(resolve_application_mode())
            # Preserve pre-injected dependencies if a test harness already wired them
            if api_mod._clock is not None and api_mod._decision_store is not None:
                return
            if self.clock is None:
                self.clock = RealtimeClock()
            if self.health_monitor is None:
                self.health_monitor = HealthMonitor(maxlen=1000)
            if self.decision_store is None:
                self.decision_store = DecisionStore(ttl_sec=60.0)
            if self.signal_controller is None:
                self.signal_controller = SignalStateMachine(
                    green_min_sec=15.0,
                    green_max_sec=15.0,
                    emergency_max_sec=30.0,
                    yellow_sec=3.0,
                    all_red_sec=2.0,
                    initial_road=1,
                )
            inject_dependencies(
                self.clock,
                self.health_monitor,
                self.decision_store,
                self.signal_controller,
                self.pipeline,
            )
            register_runtime_controller(self.start, self.stop)
            if not (self.pipeline and self.pipeline.is_running):
                set_runtime_status("STOPPED", None)

    def _get_or_create_detector(self, mode: str):
        if mode == "PRODUCTION":
            if not os.path.isfile(_TRAFFIC_ONNX):
                raise FileNotFoundError(f"Traffic ONNX model missing: {_TRAFFIC_ONNX}")
            if not os.path.isfile(_EMERGENCY_ONNX):
                raise FileNotFoundError(f"Emergency ONNX model missing: {_EMERGENCY_ONNX}")
            if self._detector is not None and self._detector_mode == "PRODUCTION":
                return self._detector
            import yaml
            from detection.factory import create_detector

            with open(_MODELS_YAML, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            self._detector = create_detector("dual_inference", cfg)
            self._detector_mode = "PRODUCTION"
            return self._detector

        if self._detector is not None and self._detector_mode == mode:
            return self._detector
        self._detector = MockDetector()
        self._detector_mode = mode
        return self._detector

    def start(self) -> dict:
        """Validate assets/models and start all four pipelines + control loop idempotently."""
        with self._lock:
            if (
                self.pipeline is not None
                and self.pipeline.is_running
                and self.control_thread is not None
                and self.control_thread.is_alive()
            ):
                set_runtime_status("RUNNING", None)
                sources_snapshot = get_active_sources_snapshot()
                return {
                    "status": "already_running",
                    "runtime_status": "RUNNING",
                    "application_mode": resolve_application_mode(),
                    "running": True,
                    "sources": {r: sources_snapshot[r]["filename"] for r in sources_snapshot},
                }

            set_runtime_status("STARTING", None)
            requested_mode = os.environ.get("UVH_MODE", "MOCK_ONLY")
            effective_mode = _auto_detect_mode(requested_mode)
            app_mode = resolve_application_mode(effective_mode)
            set_application_mode(app_mode)

            sources_snapshot = get_active_sources_snapshot()
            video_paths = _validate_video_sources(sources_snapshot)
            detector = self._get_or_create_detector(effective_mode)

            # Ensure any stale previous worker is stopped cleanly before re-creating
            if self.control_thread is not None and self.control_thread.is_alive():
                self._stop_event.set()
                self.control_thread.join(timeout=3.0)
            if self.pipeline is not None and self.pipeline.is_running:
                self.pipeline.stop()

            self.clock = RealtimeClock()
            self.health_monitor = HealthMonitor(maxlen=1000)
            self.decision_store = DecisionStore(ttl_sec=60.0)
            self.signal_controller = SignalStateMachine(
                green_min_sec=15.0,
                green_max_sec=15.0,
                emergency_max_sec=30.0,
                yellow_sec=3.0,
                all_red_sec=2.0,
                initial_road=1,
            )

            if self.db_path and self.analytics_logger is None:
                os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
                from analytics.logger import AnalyticsLogger

                self.analytics_logger = AnalyticsLogger(db_path=self.db_path)
                self.analytics_logger.start()

            burst_enabled = os.environ.get("UVH26_EMERGENCY_CANDIDATE_BURST", "true").lower() in ("true", "1", "yes")
            traffic_cadence = int(os.environ.get("UVH_TRAFFIC_CADENCE", "4"))
            self.pipeline = VideoPipeline(
                video_paths=video_paths,
                clock=self.clock,
                decision_store=self.decision_store,
                health_monitor=self.health_monitor,
                signal_controller=self.signal_controller,
                detector=detector,
                roads_yaml=_ROADS_YAML,
                mode=effective_mode,
                emergency_candidate_burst_enabled=burst_enabled,
                traffic_cadence=traffic_cadence,
            )
            self.pipeline.analytics_logger = self.analytics_logger

            inject_dependencies(
                self.clock,
                self.health_monitor,
                self.decision_store,
                self.signal_controller,
                self.pipeline,
            )

            clear_jpeg_cache()
            self._stop_event.clear()
            self.pipeline.start()

            self.control_thread = threading.Thread(
                target=control_loop,
                args=(self.clock, self.decision_store, self.health_monitor, self.signal_controller),
                kwargs={
                    "control_loop_hz": 20.0,
                    "system_running": lambda: not self._stop_event.is_set(),
                    "analytics_logger": self.analytics_logger,
                },
                daemon=True,
                name="ControlLoop",
            )
            self.control_thread.start()

            if not self.pipeline.is_running or not self.control_thread.is_alive():
                self.stop()
                raise RuntimeError("Failed to start VideoPipeline and SignalStateMachine control loop.")

            set_runtime_status("RUNNING", None)
            logger.info(
                "[Server] Four-road runtime started (app_mode=%s, engine_mode=%s, sources=%s)",
                app_mode,
                effective_mode,
                {r: sources_snapshot[r]["filename"] for r in sources_snapshot},
            )
            return {
                "status": "started",
                "runtime_status": "RUNNING",
                "application_mode": app_mode,
                "running": True,
                "sources": {r: sources_snapshot[r]["filename"] for r in sources_snapshot},
            }

    def stop(self) -> dict:
        """Stop all decoders, inference workers, and control loop cleanly."""
        with self._lock:
            was_running = bool(
                (self.pipeline and self.pipeline.is_running)
                or (self.control_thread and self.control_thread.is_alive())
            )
            if was_running:
                set_runtime_status("STOPPING", None)

            self._stop_event.set()
            if self.control_thread is not None and self.control_thread.is_alive():
                self.control_thread.join(timeout=3.0)
            self.control_thread = None

            if self.pipeline is not None:
                if self.pipeline.is_running:
                    self.pipeline.stop()
                self.pipeline.display_frames.clear()
                for rid in list(self.pipeline.display_seq.keys()):
                    self.pipeline.display_seq[rid] = 0
                self.pipeline.latest_tracks.clear()
                self.pipeline.latest_emergencies.clear()
                for rid in list(self.pipeline.ai_fps_rates.keys()):
                    self.pipeline.ai_fps_rates[rid] = 0.0

            if self.decision_store is not None:
                self.decision_store.clear()
            if self.signal_controller is not None:
                self.signal_controller._current_phase_is_emergency = False
                self.signal_controller._emergency_preemption = False
                if hasattr(self.signal_controller, "_emergency_preemption_latched"):
                    self.signal_controller._emergency_preemption_latched = False

            clear_jpeg_cache()
            set_runtime_status("STOPPED", None)
            return {
                "status": "stopped" if was_running else "already_stopped",
                "runtime_status": "STOPPED",
                "application_mode": resolve_application_mode(),
                "running": False,
                "stopped_epoch": get_runtime_stopped_epoch(),
                "upload_allowed": is_runtime_stopped(),
            }

    def shutdown(self) -> None:
        """Release all runtime resources on FastAPI shutdown."""
        from dashboard.auth import session_manager
        import dashboard.api as api_mod

        logger.info("[Server] Shutting down UVH-26 runtime and releasing resources...")
        self.stop()
        with self._lock:
            if self.analytics_logger is not None:
                try:
                    self.analytics_logger.stop()
                except Exception as exc:
                    logger.warning("[Server] AnalyticsLogger shutdown warning: %s", exc)
                self.analytics_logger = None
            session_manager.clear_all()
            api_mod._notify_sse()
        logger.info("[Server] UVH-26 shutdown complete.")


runtime_manager = DashboardRuntime()


@asynccontextmanager
async def _dashboard_lifespan(_app):
    runtime_manager.initialize_idle()
    try:
        yield
    finally:
        runtime_manager.shutdown()


app.router.lifespan_context = _dashboard_lifespan


def start_system(mode="MOCK_ONLY", db_path=None):
    """Backward-compatible helper to start the full system immediately."""
    os.environ["UVH_MODE"] = mode
    if db_path is not None:
        runtime_manager.db_path = db_path
    runtime_manager.initialize_idle()
    runtime_manager.start()
    return runtime_manager.pipeline, runtime_manager.control_thread


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    logger.info("Starting Dashboard Server on http://%s:%s (single-worker mode)", host, port)
    uvicorn.run(app, host=host, port=port, workers=1)
