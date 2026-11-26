"""
tests/test_v120_acceptance_closure.py
Regression tests for UVH-26 Final Acceptance Closure:
1. SignalStateMachine enforces >= 3.0s YELLOW and >= 2.0s ALL-RED in real monotonic time.
2. Dashboard per_road_diagnostics exposes separate cumulative Emergency ONNX FPS,
   Traffic ONNX FPS, Camera FPS, Display FPS, and Total inference FPS.
"""

import time

from control.clock import RealtimeClock
from control.decision_store import DecisionStore
from control.signal_state_machine import ALL_RED_CLEARANCE, GREEN, YELLOW, SignalStateMachine
from dashboard.api import build_dashboard_state, inject_dependencies
from system_health.health_monitor import HealthMonitor


def test_signal_fsm_minimum_yellow_and_all_red_monotonic():
    """Every YELLOW phase must last >= 3.0s and every ALL-RED phase >= 2.0s in real monotonic time."""
    clock = RealtimeClock()
    fsm = SignalStateMachine(
        green_min_sec=1.0,
        green_max_sec=15.0,
        emergency_max_sec=30.0,
        yellow_sec=3.0,
        all_red_sec=2.0,
        initial_road=1,
    )
    t0 = clock.now()
    fsm.tick(t0, "NORMAL")

    # Trigger emergency preemption after 1.1s of GREEN
    time.sleep(1.1)
    t_req = clock.now()
    assert fsm.request_transition(4, t_req, reason="EMERGENCY_PREEMPTION") is True
    assert fsm.tick(t_req, "EMERGENCY") == YELLOW
    t_yellow_start = fsm.get_phase_start_time()

    # Poll at 50ms intervals while repeatedly sending emergency & normal requests
    t_all_red_start = None
    t_green_start = None
    while clock.now() - t_yellow_start < 6.0:
        now = clock.now()
        fsm.request_transition(4, now, reason="EMERGENCY_PREEMPTION")
        fsm.request_transition(2, now, reason="NORMAL_PRIORITY")
        state = fsm.tick(now, "EMERGENCY")
        if state == ALL_RED_CLEARANCE and t_all_red_start is None:
            t_all_red_start = fsm.get_phase_start_time()
        elif state == GREEN and fsm.active_road == 4:
            t_green_start = fsm.get_phase_start_time()
            break
        time.sleep(0.05)

    assert t_all_red_start is not None, "FSM never entered ALL_RED_CLEARANCE"
    assert t_green_start is not None, "FSM never entered Road 4 Emergency GREEN"
    assert (t_all_red_start - t_yellow_start) >= 3.0, (
        f"YELLOW lasted {t_all_red_start - t_yellow_start:.3f}s < 3.0s"
    )
    assert (t_green_start - t_all_red_start) >= 2.0, (
        f"ALL-RED lasted {t_green_start - t_all_red_start:.3f}s < 2.0s"
    )


def test_per_road_diagnostics_exposes_separate_fps_metrics():
    """per_road_diagnostics must separate cumulative Emergency FPS, Traffic FPS, Camera FPS, and Display FPS."""
    clock = RealtimeClock()
    health = HealthMonitor(maxlen=100)
    store = DecisionStore(ttl_sec=60.0)
    fsm = SignalStateMachine(initial_road=1)

    class _StubPipe:
        is_running = True
        video_paths = {1: "r1", 2: "r2", 3: "r3", 4: "r4"}
        display_seq = {1: 100, 2: 200, 3: 100, 4: 100}
        display_frames = {1: object(), 2: object(), 3: object(), 4: object()}
        decoded_frame_counts = {1: 250, 2: 500, 3: 300, 4: 600}
        source_fps = {1: 25.0, 2: 50.0, 3: 29.97, 4: 60.0}
        ai_fps_rates = {1: 1.47, 2: 1.47, 3: 1.47, 4: 0.98}
        _inference_start_wall_ts = time.time() - 10.0
        road_diagnostics = {
            rid: {
                "frames_captured": 250,
                "emergency_inference_calls": 20,
                "traffic_inference_calls": 5,
                "duplicate_frames_skipped": 3,
                "raw_emergency_detections": 0,
                "qualifying_candidates": 0,
                "qualified_detections": 0,
                "confirmed_emergencies": 0,
            }
            for rid in (1, 2, 3, 4)
        }
        latency_stats = {}
        fairness_scheduler = None
        emergency_history = []
        _decoder_threads = []

    inject_dependencies(clock, health, store, fsm, _StubPipe())
    state = build_dashboard_state()
    diag4 = state["telemetry"]["per_road_diagnostics"][4]

    assert diag4["emergency_inference_calls"] == 20
    assert diag4["traffic_inference_calls"] == 5
    assert diag4["duplicate_frames_skipped"] == 3
    assert 1.8 <= diag4["emergency_inference_fps"] <= 2.2
    assert 0.4 <= diag4["traffic_inference_fps"] <= 0.6
    assert diag4["emergency_window_fps"] == 0.98
    assert diag4["camera_fps"] == 60.0
    assert diag4["display_fps"] >= 9.0
    assert 2.2 <= diag4["total_inference_fps"] <= 2.8
