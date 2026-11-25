"""
dashboard/server.py
===================
Runner script that starts the UVH-26 traffic system and the FastAPI dashboard.
"""

import sys
import os
import threading
import time
import uvicorn
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from control.clock import RealtimeClock, SimulationClock
from control.decision_store import DecisionStore
from control.signal_state_machine import SignalStateMachine
from system_health.health_monitor import HealthMonitor
from control.main_loop import control_loop
from control.video_pipeline import VideoPipeline
from dashboard.api import app, inject_dependencies

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Dummy detector for when we don't have real YOLO weights loaded in the dashboard runner
class MockDetector:
    def detect(self, frame):
        time.sleep(0.01)
        return []

_TRAFFIC_WEIGHTS = os.path.join(
    os.path.dirname(__file__), "..", "weights", "YOLOv11-S", "UVH-26-MV-YOLOv11-S.pt"
)


def _auto_detect_mode(requested_mode: str) -> str:
    """If mode is MOCK_ONLY and real weights are present, upgrade to PRODUCTION."""
    if requested_mode in ("PRODUCTION", "MOCK"):
        return requested_mode
    # MOCK_ONLY (the env-var default) — check if weights are actually present
    if os.path.isfile(_TRAFFIC_WEIGHTS):
        logger.info(
            "Auto-upgrading UVH_MODE from %s → PRODUCTION (weights found at %s)",
            requested_mode, _TRAFFIC_WEIGHTS
        )
        return "PRODUCTION"
    return requested_mode


def start_system(mode="MOCK_ONLY", db_path=None):
    """Initialize core traffic control components."""
    mode = _auto_detect_mode(mode)
    clock = RealtimeClock()
    decision_store = DecisionStore(ttl_sec=60.0)
    health_monitor = HealthMonitor(maxlen=1000)
    signal_controller = SignalStateMachine(
        green_min_sec=15.0,
        green_max_sec=15.0,
        emergency_max_sec=30.0,
        yellow_sec=3.0,
        all_red_sec=2.0,
        initial_road=1
    )
    
    analytics_logger = None
    if db_path:
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        from analytics.logger import AnalyticsLogger
        analytics_logger = AnalyticsLogger(db_path=db_path)
        analytics_logger.start()

    if mode == "PRODUCTION":
        import yaml
        from detection.factory import create_detector
        with open(os.path.join(os.path.dirname(__file__), "..", "configs", "models.yaml")) as f:
            cfg = yaml.safe_load(f)
        detector = create_detector('dual_inference', cfg)
    else:
        detector = MockDetector()

    pipeline = VideoPipeline(
        video_paths={1: "uploads/road1.mp4", 2: "uploads/road2.mp4", 3: "uploads/road3.mp4", 4: "uploads/road4.mp4"},
        clock=clock,
        decision_store=decision_store,
        health_monitor=health_monitor,
        signal_controller=signal_controller,
        detector=detector,
        roads_yaml=os.path.join(os.path.dirname(__file__), "..", "configs", "roads.yaml"),
        mode=mode
    )
    pipeline.analytics_logger = analytics_logger

    # Inject instances into dashboard API
    inject_dependencies(clock, health_monitor, decision_store, signal_controller, pipeline)

    # Start VideoPipeline immediately — RC-1 fix.
    # Previously this was gated behind /api/start, so the pipeline was never
    # running, causing OFFLINE mode (no frames → camera_timeout → OFFLINE).
    pipeline.start()
    logger.info("[Server] VideoPipeline started (mode=%s)", mode)

    # Start Control Loop in background
    control_thread = threading.Thread(
        target=control_loop,
        args=(clock, decision_store, health_monitor, signal_controller),
        kwargs={
            "control_loop_hz": 20.0,
            "system_running": lambda: True,
            "analytics_logger": analytics_logger
        },
        daemon=True,
        name="ControlLoop"
    )
    control_thread.start()

    return pipeline, control_thread

if __name__ == "__main__":
    mode = os.environ.get("UVH_MODE", "MOCK_ONLY")
    db_path = os.environ.get("DB_PATH", os.path.join(os.environ.get("DATA_DIR", "data"), "analytics.db"))
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))

    logger.info("Starting UVH-26 Core System...")
    pipeline, control_thread = start_system(mode=mode, db_path=db_path)

    logger.info(f"Starting Dashboard Server on http://{host}:{port}")
    try:
        uvicorn.run(app, host=host, port=port)
    finally:
        if getattr(pipeline, "analytics_logger", None):
            pipeline.analytics_logger.stop()
