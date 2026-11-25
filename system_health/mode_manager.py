"""
system_health/mode_manager.py
==============================
Pure-function mode computation for the UVH-26 traffic system.

This module has NO state and NO reference to HealthMonitor.
It is called ONLY from HealthMonitor.get_snapshot() — that is the single
place where system_mode is computed.  Any second computation of system_mode
elsewhere is a bug by definition.

Priority order (OFFLINE beats everything; NORMAL is the residual):
    1. OFFLINE
    2. EMERGENCY
    3. DEGRADED
    4. NORMAL

All thresholds come from a Thresholds dataclass populated from
configs/health_thresholds.yaml — no numeric literals in this file.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Thresholds — populated from YAML at HealthMonitor construction time
# ---------------------------------------------------------------------------

@dataclass
class Thresholds:
    camera_timeout_sec:             float = 3.0
    max_consecutive_model_failures: int   = 5
    critical_model_name:            str   = "yolov11s"
    emergency_event_ttl_sec:        float = 15.0
    degraded_drop_rate_threshold:   float = 0.15
    frame_drop_rate_window:         int   = 300
    degraded_queue_stall_sec:       float = 5.0
    queue_max_capacity:             int   = 100
    degraded_decision_stall_sec:    float = 3.0


def load_thresholds(yaml_path: Optional[str] = None) -> Thresholds:
    """Load thresholds from configs/health_thresholds.yaml.

    Falls back to hardcoded defaults if yaml is missing/unreadable —
    this keeps the system operational even during config-file mishaps.
    """
    if yaml_path is None:
        import os
        yaml_path = os.path.join(
            os.path.dirname(__file__), "..", "configs", "health_thresholds.yaml"
        )
    try:
        import yaml  # type: ignore[import]
        with open(yaml_path, "r") as f:
            raw = yaml.safe_load(f)
        h = raw.get("health", {})
        return Thresholds(
            camera_timeout_sec             = float(h.get("camera_timeout_sec",             3.0)),
            max_consecutive_model_failures = int(  h.get("max_consecutive_model_failures", 5)),
            critical_model_name            = str(  h.get("critical_model_name",            "yolov11s")),
            emergency_event_ttl_sec        = float(h.get("emergency_event_ttl_sec",        15.0)),
            degraded_drop_rate_threshold   = float(h.get("degraded_drop_rate_threshold",   0.15)),
            frame_drop_rate_window         = int(  h.get("frame_drop_rate_window",         300)),
            degraded_queue_stall_sec       = float(h.get("degraded_queue_stall_sec",       5.0)),
            queue_max_capacity             = int(  h.get("queue_max_capacity",             100)),
            degraded_decision_stall_sec    = float(h.get("degraded_decision_stall_sec",    3.0)),
        )
    except Exception:
        return Thresholds()  # safe defaults


# ---------------------------------------------------------------------------
# Internal state shape (passed in by HealthMonitor; no HealthMonitor import)
# ---------------------------------------------------------------------------

@dataclass
class _MonitorState:
    """Snapshot of HealthMonitor's internal state, passed by value to compute().

    All fields are plain Python types — no deques, no locks — so compute()
    remains a pure function with no side effects.
    """
    # Camera
    camera_connected:                bool
    last_successful_frame_timestamp: Optional[float]  # epoch seconds or None
    roi_mismatch:                    bool

    # Models: {model_name: consecutive_failures}
    model_consecutive_failures:      dict   # str -> int
    # Models: {model_name: last_success_timestamp}
    model_last_success_ts:           dict   # str -> Optional[float]

    # Frame pipeline
    frame_drop_rate:                 float  # 0.0–1.0, rolling window
    queue_depth:                     int
    queue_at_max_since:              Optional[float]  # epoch or None

    # Decision
    last_successful_decision_timestamp: Optional[float]
    decision_stale:                     bool

    # External Subsystems
    subsystems:                         dict  # str -> bool (True=healthy)

    # Emergency
    last_emergency_event:            Optional[object]  # EmergencyRecord | None
    last_emergency_event_wall_time:  Optional[float]   # when it was reported


# ---------------------------------------------------------------------------
# compute() — the single place where system_mode is determined
# ---------------------------------------------------------------------------

def compute(
    state: _MonitorState,
    thresholds: Thresholds,
    now: Optional[float] = None,
) -> tuple[str, list[str]]:
    """Compute system_mode and degraded_reasons from a state snapshot."""
    if now is None:
        now = time.time()

    # =========================================================================
    # 1. OFFLINE — evaluated FIRST; a dead camera or dead primary model means
    #    the system cannot safely claim anything else.
    # =========================================================================
    offline = False

    if not state.camera_connected:
        offline = True

    if not offline and state.last_successful_frame_timestamp is not None:
        frame_age = now - state.last_successful_frame_timestamp
        if frame_age > thresholds.camera_timeout_sec:
            offline = True
    elif not offline and state.last_successful_frame_timestamp is None:
        # Never received a frame — not offline on startup, but if camera was
        # expected (camera_connected was previously True and is now stale):
        # We defer this: the camera_connected flag itself is authoritative.
        pass

    if not offline:
        crit = thresholds.critical_model_name
        crit_failures = state.model_consecutive_failures.get(crit, 0)
        if crit_failures >= thresholds.max_consecutive_model_failures:
            offline = True

    if offline:
        return "OFFLINE", []

    # =========================================================================
    # 2. EMERGENCY — active emergency event within TTL
    # =========================================================================
    if state.last_emergency_event is not None:
        evt = state.last_emergency_event
        evt_state = getattr(evt, "state", None)
        if evt_state in ("APPROACHING", "CROSSED"):
            evt_age = now - (state.last_emergency_event_wall_time or now)
            if evt_age <= thresholds.emergency_event_ttl_sec:
                return "EMERGENCY", []

    # =========================================================================
    # 3. DEGRADED — collect all firing conditions
    # =========================================================================
    degraded_reasons: list[str] = []

    # 3a. High frame drop rate
    if state.frame_drop_rate > thresholds.degraded_drop_rate_threshold:
        degraded_reasons.append("high_frame_drop")

    # 3b. Queue stall (queue at max for > stall threshold)
    if state.queue_at_max_since is not None:
        stall_duration = now - state.queue_at_max_since
        if stall_duration > thresholds.degraded_queue_stall_sec:
            degraded_reasons.append("queue_stall")

    # 3c. Non-critical emergency model failure
    emg_failures = state.model_consecutive_failures.get("emergency_v1", 0)
    if emg_failures >= thresholds.max_consecutive_model_failures:
        degraded_reasons.append("emergency_model_failure")

    # 3d. Decision engine stall (frames arriving but decisions are stale)
    frames_arriving = (
        state.last_successful_frame_timestamp is not None
        and (now - state.last_successful_frame_timestamp) <= thresholds.camera_timeout_sec
    )
    if frames_arriving and state.last_successful_decision_timestamp is not None:
        decision_age = now - state.last_successful_decision_timestamp
        if decision_age > thresholds.degraded_decision_stall_sec:
            degraded_reasons.append("decision_stall")
            
    # Determine if we have any CORE degraded reasons that force round-robin
    core_degraded = len(degraded_reasons) > 0

    # 3f. Subsystem failures and ROI mismatches are informational only — they do NOT
    # by themselves force DEGRADED/round-robin.
    for name, healthy in state.subsystems.items():
        if not healthy:
            degraded_reasons.append(f"{name}_failing")

    # 3g. ROI Mismatch (informational; does NOT force round-robin)
    if state.roi_mismatch:
        degraded_reasons.append("roi_mismatch")

    if core_degraded:
        return "DEGRADED", degraded_reasons

    # =========================================================================
    # 4. NORMAL — residual (may still contain subsystem warnings in degraded_reasons)
    # =========================================================================
    return "NORMAL", degraded_reasons
