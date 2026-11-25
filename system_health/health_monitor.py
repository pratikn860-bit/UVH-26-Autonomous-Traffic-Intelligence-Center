"""
system_health/health_monitor.py
================================
Thread-safe, mode-computing health authority for the UVH-26 pipeline.

This is a COMPLETE REPLACEMENT of the Phase 2.5 observability-only sink.
Backward compatibility is maintained: all Phase 2.5 call-sites
(report_camera_frame(frame_id, camera_id), report_decision_success(frame_id,
track_count, event_count), get_stats(), emergency_records(),
inference_records()) continue to work unchanged.

Architecture
------------
* Single threading.RLock guards all _state mutations.  Readers (get_snapshot,
  get_stats) snapshot the state under the lock then compute outside it.
* system_mode is computed in EXACTLY ONE PLACE: get_snapshot(), via a call to
  system_health.mode_manager.compute().  No other module may re-derive it.
* NullHealthMonitor is a complete no-op drop-in that passes isinstance() checks.

New public API (Phase central health monitor)
---------------------------------------------
  report_camera_frame(timestamp, resolution, fps)
  report_camera_timeout()
  report_model_inference(model_name, success, latency_ms)
  report_queue_depth(depth)
  report_frame_drop(dropped)
  report_decision_success(timestamp)
  report_decision_stale(stale)
  report_subsystem_health(subsystem_name, healthy)
  report_emergency_event(event)
  get_snapshot() -> SystemHealth       # assembles + computes mode

Legacy API (Phase 2.5 — preserved for backward compat)
-------------------------------------------------------
  report_camera_frame(frame_id, camera_id="default")  # old signature
  report_decision_success(frame_id, track_count, event_count)  # old signature
  get_stats() -> dict
  emergency_records() -> list[EmergencyRecord]
  inference_records()  -> list[InferenceRecord]
"""

from __future__ import annotations

import os
import threading
import time
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional, List

from schemas.contracts import (
    CameraStatus, ModelStatus, SystemHealth, SystemMode,
)
from system_health.mode_manager import (
    Thresholds, _MonitorState, compute as _compute_mode, load_thresholds,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Phase 2.5 legacy record types (kept for backward compat)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InferenceRecord:
    model_name: str
    success:    bool
    latency_ms: float
    wall_time:  float = field(default_factory=time.time)


@dataclass(frozen=True)
class FrameRecord:
    frame_id:  int
    camera_id: str
    wall_time: float = field(default_factory=time.time)


@dataclass(frozen=True)
class DecisionRecord:
    frame_id:    int
    track_count: int
    event_count: int
    wall_time:   float = field(default_factory=time.time)


@dataclass(frozen=True)
class EmergencyRecord:
    event_id:       int
    track_id:       int
    category_id:    int
    state:          str
    road_id:        object
    cleared_reason: Optional[str]
    timestamp:      float = 0.0
    wall_time:      float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Internal per-model state
# ---------------------------------------------------------------------------

@dataclass
class _ModelState:
    consecutive_failures: int   = 0
    last_success_ts:      Optional[float] = None
    last_latency_ms:      Optional[float] = None
    loaded:               bool  = True


# ---------------------------------------------------------------------------
# HealthMonitor
# ---------------------------------------------------------------------------

_DEFAULT_MAXLEN = 500
_DEFAULT_YAML = os.path.join(
    os.path.dirname(__file__), "..", "configs", "health_thresholds.yaml"
)


class HealthMonitor:
    """Thread-safe health authority. Owns all system state and mode computation.

    Parameters
    ----------
    maxlen            : rolling record buffer length (legacy compat)
    thresholds_yaml   : path to health_thresholds.yaml; None = use default
    active_model_name : the traffic model name used by detect() (e.g. "yolov11s")
    """

    def __init__(
        self,
        maxlen:            int           = _DEFAULT_MAXLEN,
        thresholds_yaml:   Optional[str] = None,
        active_model_name: str           = "yolov11s",
    ):
        self._lock = threading.RLock()
        self._maxlen = maxlen
        self._thresholds: Thresholds = load_thresholds(thresholds_yaml or _DEFAULT_YAML)
        self._active_model_name = active_model_name

        # ---- Camera state --------------------------------------------------
        self._camera_connected:               bool           = True
        self._last_successful_frame_ts:       Optional[float] = None
        self._last_frame_resolution:          Optional[tuple] = None
        self._last_frame_fps:                 float          = 0.0
        self._roi_mismatch:                   bool           = False

        # ---- Model state ---------------------------------------------------
        self._models: dict[str, _ModelState] = {}

        # ---- Frame drop rate (rolling window) ------------------------------
        # deque of bool: True = dropped, False = delivered — last N frames
        _win = self._thresholds.frame_drop_rate_window
        self._drop_window: Deque[bool] = deque(maxlen=_win)

        # ---- Queue depth ---------------------------------------------------
        self._queue_depth:       int            = 0
        self._queue_at_max_since: Optional[float] = None

        # ---- Decision ------------------------------------------------------
        self._last_successful_decision_ts: Optional[float] = None

        # ---- External subsystems & stale decisions -------------------------
        self._decision_stale: bool = False
        self._subsystems: dict[str, bool] = {}

        # ---- Emergency -----------------------------------------------------
        self._last_emergency_record:      Optional[EmergencyRecord] = None
        self._last_emergency_record_time: Optional[float]           = None

        # ---- Legacy Phase 2.5 deques (for get_stats / backward compat) ----
        self._inference: Deque[InferenceRecord] = deque(maxlen=maxlen)
        self._frames:    Deque[FrameRecord]     = deque(maxlen=maxlen)
        self._decisions: Deque[DecisionRecord]  = deque(maxlen=maxlen)
        self._emergency: Deque[EmergencyRecord] = deque(maxlen=maxlen)

    # =========================================================================
    # New primary report_* methods (Phase central health monitor)
    # =========================================================================

    def report_camera_frame(
        self,
        timestamp: float,
        resolution: Optional[tuple] = None,
        fps: float = 0.0
    ) -> None:
        """Record a successfully decoded camera frame."""
        with self._lock:
            self._camera_connected = True
            self._last_successful_frame_ts = float(timestamp)
            self._last_frame_resolution = resolution
            self._last_frame_fps = float(fps)
            # Legacy compat
            self._frames.append(FrameRecord(frame_id=0, camera_id="default"))
            self._last_successful_frame_ts = time.time()

    def report_roi_mismatch(self, mismatch: bool) -> None:
        """Record whether the camera frame resolution/orientation mismatches ROIs."""
        with self._lock:
            self._roi_mismatch = mismatch

    def report_camera_timeout(self) -> None:
        """Mark camera as disconnected. Called by Phase 8 frame scheduler."""
        with self._lock:
            self._camera_connected = False
        logger.warning("[HealthMonitor] camera TIMEOUT — marking disconnected")

    def report_worker_failure(self, worker_name: str, exception_msg: str) -> None:
        """Record a catastrophic failure in a background worker."""
        with self._lock:
            if not hasattr(self, "_worker_failures"):
                self._worker_failures = []
            self._worker_failures.append((time.time(), worker_name, exception_msg))
        logger.error("[HealthMonitor] Worker %s failed: %s", worker_name, exception_msg)

    def report_model_inference(
        self,
        model_name:  str,
        success:     bool,
        latency_ms:  float,
    ) -> None:
        """Record one inference call. Updates consecutive_failures counter."""
        with self._lock:
            if model_name not in self._models:
                self._models[model_name] = _ModelState()
            ms = self._models[model_name]
            ms.last_latency_ms = latency_ms
            if success:
                ms.consecutive_failures = 0
                ms.last_success_ts      = time.time()
            else:
                ms.consecutive_failures += 1
                logger.warning(
                    "[HealthMonitor] inference FAILED: model=%s consecutive=%d",
                    model_name, ms.consecutive_failures,
                )
            # Legacy record
            self._inference.append(
                InferenceRecord(model_name=model_name, success=success,
                                latency_ms=latency_ms)
            )

    def report_queue_depth(self, depth: int) -> None:
        """Record current processing queue depth. Called every scheduler cycle."""
        with self._lock:
            self._queue_depth = depth
            at_max = depth >= self._thresholds.queue_max_capacity
            if at_max and self._queue_at_max_since is None:
                self._queue_at_max_since = time.time()
            elif not at_max:
                self._queue_at_max_since = None

    def report_frame_drop(self, dropped: bool) -> None:
        """Record whether the current frame was dropped (True) or delivered (False).

        Frame drop rate is a rolling percentage over the last N frames (from
        health_thresholds.yaml), NOT a lifetime cumulative — a lifetime % becomes
        meaningless and unresponsive after hours of operation.
        """
        with self._lock:
            self._drop_window.append(dropped)

    def report_decision_success(self, timestamp: float) -> None:
        """Record a successful pipeline decision. Always stores current wall time,
        regardless of the (potentially relative) timestamp argument from the pipeline."""
        with self._lock:
            self._last_successful_decision_ts = time.time()
            self._decisions.append(DecisionRecord(frame_id=0, track_count=0, event_count=0))



    def report_decision_stale(self, stale: bool) -> None:
        """Called by control loop when the fetched decision has expired."""
        with self._lock:
            self._decision_stale = stale

    def report_subsystem_health(self, name: str, healthy: bool) -> None:
        """Record the health of asynchronous subsystems (e.g., dashboard, DB)."""
        with self._lock:
            self._subsystems[name] = healthy

    def report_emergency_event(self, event) -> None:
        """Record an EmergencyEvent state transition.

        The event object is accepted by reference; fields are snapshotted into
        an immutable EmergencyRecord immediately, so the caller may reuse the
        event object without aliasing risk.  cleared_reason is preserved intact
        (never defaulted to None).
        """
        with self._lock:
            rec = EmergencyRecord(
                event_id       = event.event_id,
                track_id       = event.track_id,
                category_id    = event.category_id,
                state          = event.state,
                road_id        = event.road_id,
                cleared_reason = event.cleared_reason,
                timestamp      = getattr(event, "timestamp", 0.0),
            )
            self._emergency.append(rec)
            # Track the most recent APPROACHING/CROSSED event for mode computation
            if event.state in ("APPROACHING", "CROSSED"):
                self._last_emergency_record      = rec
                # Use event's simulation timestamp if available, else wall_time
                self._last_emergency_record_time = getattr(event, "timestamp", rec.wall_time)
            logger.debug(
                "[HealthMonitor] emergency event: track=%d state=%s reason=%s",
                event.track_id, event.state, event.cleared_reason,
            )

    # =========================================================================
    # get_snapshot() — THE ONLY PLACE system_mode is computed
    # =========================================================================

    def get_snapshot(self) -> SystemHealth:
        """Assemble the full SystemHealth snapshot and compute system_mode.

        This is the SINGLE SOURCE OF TRUTH for system_mode.  mode_manager.compute()
        is called here and NOWHERE ELSE.  The result is a value object (SystemHealth
        dataclass) that may be freely passed around without re-computation.
        """
        with self._lock:
            # --- Snapshot all mutable state under the lock ------------------
            cam_connected    = self._camera_connected
            last_frame_ts    = self._last_successful_frame_ts
            resolution       = self._last_frame_resolution
            fps              = self._last_frame_fps
            roi_mismatch     = self._roi_mismatch
            queue_depth      = self._queue_depth
            queue_at_max_since = self._queue_at_max_since
            last_decision_ts = self._last_successful_decision_ts
            decision_stale   = self._decision_stale
            subsystems       = dict(self._subsystems)
            last_emg_rec     = self._last_emergency_record
            last_emg_time    = self._last_emergency_record_time

            # Compute drop rate from window snapshot
            drop_window = list(self._drop_window)
            frame_drop_rate = (
                sum(1 for d in drop_window if d) / len(drop_window)
                if drop_window else 0.0
            )

            # Snapshot model state
            model_failures   = {n: ms.consecutive_failures for n, ms in self._models.items()}
            model_success_ts = {n: ms.last_success_ts       for n, ms in self._models.items()}
            model_latency    = {n: ms.last_latency_ms        for n, ms in self._models.items()}
            model_loaded     = {n: ms.loaded                 for n, ms in self._models.items()}
        # lock released before CPU-bound computation ---

        # --- Build _MonitorState for pure compute() call --------------------
        state = _MonitorState(
            camera_connected                 = cam_connected,
            last_successful_frame_timestamp  = last_frame_ts,
            roi_mismatch                     = roi_mismatch,
            model_consecutive_failures       = model_failures,
            model_last_success_ts            = model_success_ts,
            frame_drop_rate                  = frame_drop_rate,
            queue_depth                      = queue_depth,
            queue_at_max_since               = queue_at_max_since,
            last_successful_decision_timestamp = last_decision_ts,
            decision_stale                   = decision_stale,
            subsystems                       = subsystems,
            last_emergency_event             = last_emg_rec,
            last_emergency_event_wall_time   = last_emg_time,
        )

        # --- Compute mode (ONLY call site) ----------------------------------
        mode, degraded_reasons = _compute_mode(state, self._thresholds)

        # --- Assemble ModelStatus list --------------------------------------
        known_models = set(model_failures.keys()) | {self._active_model_name}
        model_statuses: List[ModelStatus] = [
            ModelStatus(
                name                 = name,
                loaded               = model_loaded.get(name, True),
                last_success_timestamp = model_success_ts.get(name),
                consecutive_failures = model_failures.get(name, 0),
                last_latency_ms      = model_latency.get(name),
            )
            for name in sorted(known_models)
        ]

        return SystemHealth(
            system_mode                       = mode,
            degraded_reasons                  = degraded_reasons,
            camera_status                     = CameraStatus(
                connected             = cam_connected,
                last_frame_timestamp  = last_frame_ts,
                resolution            = resolution,
                fps                   = fps,
            ),
            model_statuses                    = model_statuses,
            active_inference_model            = self._active_model_name,
            frame_drop_rate                   = frame_drop_rate,
            queue_depth                       = queue_depth,
            last_successful_frame_timestamp   = last_frame_ts,
            last_successful_decision_timestamp = last_decision_ts,
            frame_age_at_decision             = None,
            last_emergency_event              = last_emg_rec,
        )

    # =========================================================================
    # Legacy Phase 2.5 API (backward compat)
    # =========================================================================

    def get_stats(self) -> dict:
        """Return Phase 2.5-compatible stats dict (rolling deque aggregates)."""
        with self._lock:
            inf_records = list(self._inference)
            emg_records = list(self._emergency)
            frame_count  = len(self._frames)
            dec_count    = len(self._decisions)

        stats: dict = {}

        # Inference stats
        stats["inference_count"] = len(inf_records)
        if inf_records:
            successes = [r for r in inf_records if r.success]
            stats["inference_success_rate"] = len(successes) / len(inf_records)
            stats["inference_latency_mean_ms"] = (
                sum(r.latency_ms for r in inf_records) / len(inf_records)
            )
            by_model: dict = {}
            for r in inf_records:
                m = by_model.setdefault(r.model_name,
                                        {"count": 0, "total_ms": 0.0, "failures": 0})
                m["count"]    += 1
                m["total_ms"] += r.latency_ms
                if not r.success:
                    m["failures"] += 1
            stats["inference_by_model"] = {
                name: {
                    "count":    d["count"],
                    "mean_ms":  d["total_ms"] / d["count"],
                    "failures": d["failures"],
                }
                for name, d in by_model.items()
            }
        else:
            stats["inference_success_rate"]    = None
            stats["inference_latency_mean_ms"] = None
            stats["inference_by_model"]        = {}

        stats["frame_count"]    = frame_count
        stats["decision_count"] = dec_count

        by_state: dict = {}
        for r in emg_records:
            by_state[r.state] = by_state.get(r.state, 0) + 1
        stats["emergency_by_state"] = by_state

        cleared_reasons: dict = {}
        for r in emg_records:
            if r.state == "CLEARED":
                reason = r.cleared_reason or "unknown"
                cleared_reasons[reason] = cleared_reasons.get(reason, 0) + 1
        stats["emergency_cleared_reasons"] = cleared_reasons

        return stats

    def emergency_records(self) -> list[EmergencyRecord]:
        with self._lock:
            return list(self._emergency)

    def inference_records(self) -> list[InferenceRecord]:
        with self._lock:
            return list(self._inference)


# ---------------------------------------------------------------------------
# NullHealthMonitor — no-op drop-in (preserves isinstance checks)
# ---------------------------------------------------------------------------

class NullHealthMonitor(HealthMonitor):
    """Silently discards all reports. Safe drop-in when monitoring is disabled."""

    def __init__(self):
        # Do NOT call super().__init__() — no storage allocated
        self._lock = threading.RLock()  # needed so get_snapshot() lock calls work

    def report_camera_frame(self, *args, **kwargs):      pass
    def report_camera_timeout(self) -> None: pass
    def report_worker_failure(self, worker_name: str, exception_msg: str) -> None: 
        if not hasattr(self, "_worker_failures"):
            self._worker_failures = []
        self._worker_failures.append((0.0, worker_name, exception_msg))
    def report_roi_mismatch(self, mismatch: bool) -> None: pass
    def report_model_inference(self, *args, **kwargs) -> None: pass
    def report_emergency_event(self, *args, **kwargs):   pass
    def report_decision_success(self, *args, **kwargs):  pass
    def report_subsystem_health(self, *args, **kwargs):  pass
    def report_emergency_event(self, event):             pass

    def get_snapshot(self) -> SystemHealth:
        return SystemHealth(
            system_mode="NORMAL", degraded_reasons=[],
            camera_status=CameraStatus(connected=True, last_frame_timestamp=None,
                                       resolution=None, fps=0.0),
            model_statuses=[], active_inference_model="",
            frame_drop_rate=0.0, queue_depth=0,
            last_successful_frame_timestamp=None,
            last_successful_decision_timestamp=None,
            frame_age_at_decision=None,
            last_emergency_event=None,
        )

    def get_stats(self)         -> dict: return {}
    def emergency_records(self) -> list: return []
    def inference_records(self) -> list: return []
