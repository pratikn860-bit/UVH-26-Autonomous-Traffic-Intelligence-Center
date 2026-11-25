"""
tests/test_mode_manager.py
===========================
Behavioral tests for system_health/mode_manager.py and the full health +
signal FSM + main loop integration.

Test inventory
--------------
1.  Healthy reports across all methods → get_snapshot() returns NORMAL
2.  Camera silence > camera_timeout_sec → OFFLINE (camera reason)
3.  5 consecutive yolov11s failures → OFFLINE (critical model)
4.  5 consecutive emergency_v1 failures, yolov11s healthy → DEGRADED (non-critical)
5a. APPROACHING event within TTL → EMERGENCY mode
5b. Same event after TTL expires → NOT EMERGENCY (no stuck-forever bug)
6.  frame_drop_rate above threshold → DEGRADED with "high_frame_drop"
7a. Queue at max < stall threshold → NOT degraded from queue alone
7b. Queue at max > stall threshold → DEGRADED with "queue_stall"
8.  Signal FSM: OFFLINE mid-GREEN → YELLOW → ALL_RED → FLASHING_RED_FAILSAFE
    (safety clearance never skipped)
9.  Main loop: DEGRADED → round-robin, decision engine NOT called
"""

from __future__ import annotations

import os
import sys
import time
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from system_health.health_monitor import HealthMonitor
from system_health.mode_manager import Thresholds, _MonitorState, compute
from schemas.contracts import EmergencyEvent, RoadId
from control.signal_state_machine import (
    SignalStateMachine,
    GREEN, YELLOW, ALL_RED_CLEARANCE, FLASHING_RED_FAILSAFE,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_thresholds(**overrides) -> Thresholds:
    """Return Thresholds with sensible test defaults, with optional overrides."""
    t = Thresholds(
        camera_timeout_sec             = 3.0,
        max_consecutive_model_failures = 5,
        critical_model_name            = "yolov11s",
        emergency_event_ttl_sec        = 15.0,
        degraded_drop_rate_threshold   = 0.15,
        frame_drop_rate_window         = 300,
        degraded_queue_stall_sec       = 5.0,
        queue_max_capacity             = 100,
        degraded_decision_stall_sec    = 3.0,
    )
    for k, v in overrides.items():
        setattr(t, k, v)
    return t


def _healthy_state(**overrides) -> _MonitorState:
    """A fully healthy _MonitorState (all green flags)."""
    now = time.time()
    base = _MonitorState(
        camera_connected                 = True,
        last_successful_frame_timestamp  = now,
        roi_mismatch                     = False,
        model_consecutive_failures       = {"yolov11s": 0, "emergency_v1": 0},
        model_last_success_ts            = {"yolov11s": now, "emergency_v1": now},
        frame_drop_rate                  = 0.0,
        queue_depth                      = 0,
        queue_at_max_since               = None,
        last_successful_decision_timestamp = now,
        decision_stale                   = False,
        subsystems                       = {},
        last_emergency_event             = None,
        last_emergency_event_wall_time   = None,
    )
    for k, v in overrides.items():
        setattr(base, k, v)
    return base


from schemas.contracts import EmergencyEvent, RoadId, EmergencyState

def _make_emg_event(state: EmergencyState = "APPROACHING", event_id=1) -> EmergencyEvent:
    return EmergencyEvent(
        event_id=event_id, track_id=1, category_id=100,
        road_id=RoadId.ROAD_1, state=state,
        bbox=[100.0, 100.0, 80.0, 60.0],
    )


# ---------------------------------------------------------------------------
# Test 1 — Healthy system → NORMAL
# ---------------------------------------------------------------------------

class TestNormalMode(unittest.TestCase):

    def test_all_healthy_reports_give_normal(self):
        """Full set of healthy reports across all methods → NORMAL."""
        hm  = HealthMonitor(thresholds_yaml=None)
        now = time.time()

        hm.report_camera_frame(now, (1920, 1080), 30.0)
        hm.report_model_inference("yolov11s",    True, 15.0)
        hm.report_model_inference("emergency_v1", True,  8.0)
        hm.report_queue_depth(5)
        hm.report_frame_drop(False)
        hm.report_decision_success(now)

        snap = hm.get_snapshot()
        self.assertEqual(snap.system_mode, "NORMAL",
                         f"Expected NORMAL, got {snap.system_mode}. "
                         f"degraded_reasons={snap.degraded_reasons}")
        self.assertEqual(snap.degraded_reasons, [])

    def test_pure_compute_healthy(self):
        """compute() with a fully healthy state → NORMAL."""
        mode, reasons = compute(_healthy_state(), _make_thresholds())
        self.assertEqual(mode, "NORMAL")
        self.assertEqual(reasons, [])


# ---------------------------------------------------------------------------
# Test 2 — Camera silence → OFFLINE
# ---------------------------------------------------------------------------

class TestOfflineCamera(unittest.TestCase):

    def test_camera_disconnected_flag_triggers_offline(self):
        """report_camera_timeout() → camera_connected=False → OFFLINE."""
        hm  = HealthMonitor(thresholds_yaml=None)
        now = time.time()
        hm.report_camera_frame(now, (1920, 1080), 30.0)
        hm.report_model_inference("yolov11s", True, 10.0)
        hm.report_camera_timeout()   # <-- marks disconnected

        snap = hm.get_snapshot()
        self.assertEqual(snap.system_mode, "OFFLINE")
        self.assertFalse(snap.camera_status.connected)

    def test_stale_frame_timestamp_triggers_offline(self):
        """No frame for > camera_timeout_sec → OFFLINE via compute()."""
        past   = time.time() - 10.0   # 10 seconds ago
        state  = _healthy_state(last_successful_frame_timestamp=past)
        thresh = _make_thresholds(camera_timeout_sec=3.0)
        mode, _ = compute(state, thresh)
        self.assertEqual(mode, "OFFLINE")

    def test_recent_frame_does_not_trigger_offline(self):
        """Frame within timeout → stays NORMAL."""
        now    = time.time()
        state  = _healthy_state(last_successful_frame_timestamp=now)
        thresh = _make_thresholds(camera_timeout_sec=3.0)
        mode, _ = compute(state, thresh)
        self.assertEqual(mode, "NORMAL")


# ---------------------------------------------------------------------------
# Test 3 — Critical model (yolov11s) failures → OFFLINE
# ---------------------------------------------------------------------------

class TestCriticalModelFailureOffline(unittest.TestCase):

    def test_5_yolov11s_failures_triggers_offline(self):
        """5 consecutive yolov11s failures → OFFLINE (critical path)."""
        hm  = HealthMonitor(thresholds_yaml=None)
        now = time.time()
        hm.report_camera_frame(now, (1920, 1080), 30.0)

        for _ in range(5):
            hm.report_model_inference("yolov11s", False, 5.0)

        snap = hm.get_snapshot()
        self.assertEqual(snap.system_mode, "OFFLINE",
                         "5 yolov11s failures must produce OFFLINE")

    def test_4_yolov11s_failures_not_yet_offline(self):
        """4 consecutive yolov11s failures → NOT yet OFFLINE."""
        now   = time.time()
        state = _healthy_state(
            model_consecutive_failures={"yolov11s": 4, "emergency_v1": 0}
        )
        mode, _ = compute(state, _make_thresholds(max_consecutive_model_failures=5))
        self.assertNotEqual(mode, "OFFLINE")

    def test_success_resets_consecutive_counter(self):
        """A single success after failures resets the counter → not OFFLINE."""
        hm = HealthMonitor(thresholds_yaml=None)
        now = time.time()
        hm.report_camera_frame(now, (1920, 1080), 30.0)
        for _ in range(4):
            hm.report_model_inference("yolov11s", False, 5.0)
        hm.report_model_inference("yolov11s", True, 12.0)   # reset

        snap = hm.get_snapshot()
        self.assertNotEqual(snap.system_mode, "OFFLINE")


# ---------------------------------------------------------------------------
# Test 4 — Non-critical model (emergency_v1) failures → DEGRADED, not OFFLINE
# ---------------------------------------------------------------------------

class TestNonCriticalModelFailureDegraded(unittest.TestCase):

    def test_5_emergency_v1_failures_with_healthy_yolov11s_gives_degraded(self):
        """5 consecutive emergency_v1 failures, yolov11s healthy → DEGRADED not OFFLINE."""
        hm  = HealthMonitor(thresholds_yaml=None)
        now = time.time()
        hm.report_camera_frame(now, (1920, 1080), 30.0)
        hm.report_model_inference("yolov11s", True, 15.0)  # healthy critical

        for _ in range(5):
            hm.report_model_inference("emergency_v1", False, 5.0)

        snap = hm.get_snapshot()
        self.assertEqual(snap.system_mode, "DEGRADED",
                         f"Expected DEGRADED, got {snap.system_mode}")
        self.assertIn("emergency_model_failure", snap.degraded_reasons)

    def test_emergency_v1_failure_not_offline(self):
        """emergency_v1 failures must never push system to OFFLINE."""
        state = _healthy_state(
            model_consecutive_failures={"yolov11s": 0, "emergency_v1": 10}
        )
        mode, _ = compute(state, _make_thresholds())
        self.assertNotEqual(mode, "OFFLINE",
                            "emergency_v1 failure should never cause OFFLINE")


# ---------------------------------------------------------------------------
# Test 5a/5b — Emergency event TTL behaviour
# ---------------------------------------------------------------------------

class TestEmergencyEventTTL(unittest.TestCase):

    def test_approaching_event_within_ttl_gives_emergency_mode(self):
        """APPROACHING event reported < 15 s ago → EMERGENCY mode."""
        now = time.time()
        from system_health.health_monitor import EmergencyRecord
        rec = EmergencyRecord(
            event_id=1, track_id=1, category_id=100,
            state="APPROACHING", road_id=1, cleared_reason=None,
            wall_time=now,
        )
        state = _healthy_state(
            last_emergency_event=rec,
            last_emergency_event_wall_time=now,
        )
        mode, _ = compute(state, _make_thresholds(emergency_event_ttl_sec=15.0), now=now)
        self.assertEqual(mode, "EMERGENCY")

    def test_approaching_event_after_ttl_no_longer_emergency(self):
        """APPROACHING event reported > TTL seconds ago → NOT EMERGENCY (no stuck-forever bug)."""
        now      = time.time()
        past     = now - 30.0          # 30 seconds ago — well past 15s TTL
        from system_health.health_monitor import EmergencyRecord
        rec = EmergencyRecord(
            event_id=1, track_id=1, category_id=100,
            state="APPROACHING", road_id=1, cleared_reason=None,
            wall_time=past,
        )
        state = _healthy_state(
            last_emergency_event=rec,
            last_emergency_event_wall_time=past,
        )
        mode, _ = compute(state, _make_thresholds(emergency_event_ttl_sec=15.0), now=now)
        self.assertNotEqual(mode, "EMERGENCY",
                            "Stale emergency event must not keep system in EMERGENCY forever")

    def test_cleared_event_does_not_trigger_emergency(self):
        """A CLEARED state emergency event does NOT trigger EMERGENCY mode."""
        now = time.time()
        from system_health.health_monitor import EmergencyRecord
        rec = EmergencyRecord(
            event_id=1, track_id=1, category_id=100,
            state="CLEARED", road_id=1, cleared_reason="track_lost",
            wall_time=now,
        )
        state = _healthy_state(
            last_emergency_event=rec,
            last_emergency_event_wall_time=now,
        )
        mode, _ = compute(state, _make_thresholds(), now=now)
        self.assertNotEqual(mode, "EMERGENCY")

    def test_via_health_monitor_full_path(self):
        """Full path: report_emergency_event with APPROACHING → get_snapshot() → EMERGENCY."""
        hm  = HealthMonitor(thresholds_yaml=None)
        now = time.time()
        hm.report_camera_frame(now, (1920, 1080), 30.0)
        hm.report_model_inference("yolov11s", True, 10.0)
        hm.report_decision_success(now)

        evt = _make_emg_event("APPROACHING")
        hm.report_emergency_event(evt)

        snap = hm.get_snapshot()
        self.assertEqual(snap.system_mode, "EMERGENCY")


# ---------------------------------------------------------------------------
# Test 6 — Frame drop rate → DEGRADED
# ---------------------------------------------------------------------------

class TestFrameDropRateDegraded(unittest.TestCase):

    def test_high_drop_rate_gives_degraded(self):
        """Frame drop rate > 15% → DEGRADED with 'high_frame_drop'."""
        state = _healthy_state(frame_drop_rate=0.20)  # 20% > 15% threshold
        mode, reasons = compute(state, _make_thresholds(degraded_drop_rate_threshold=0.15))
        self.assertEqual(mode, "DEGRADED")
        self.assertIn("high_frame_drop", reasons)

    def test_drop_rate_below_threshold_not_degraded(self):
        """Frame drop rate < 15% → NOT degraded from this alone."""
        state = _healthy_state(frame_drop_rate=0.10)
        mode, reasons = compute(state, _make_thresholds(degraded_drop_rate_threshold=0.15))
        self.assertEqual(mode, "NORMAL")

    def test_drop_rate_via_report_frame_drop(self):
        """Rolling window of drops via report_frame_drop() → DEGRADED."""
        hm = HealthMonitor(thresholds_yaml=None)
        now = time.time()
        hm.report_camera_frame(now, (1920, 1080), 30.0)
        hm.report_model_inference("yolov11s", True, 10.0)
        hm.report_decision_success(now)

        # Inject 20% drops into a 10-frame window
        hm._thresholds.frame_drop_rate_window = 10
        hm._drop_window = __import__("collections").deque(maxlen=10)
        for i in range(10):
            hm.report_frame_drop(i < 3)   # 3 drops out of 10 = 30%

        snap = hm.get_snapshot()
        self.assertEqual(snap.system_mode, "DEGRADED")
        self.assertIn("high_frame_drop", snap.degraded_reasons)


# ---------------------------------------------------------------------------
# Test 7a/7b — Queue depth stall
# ---------------------------------------------------------------------------

class TestQueueStall(unittest.TestCase):

    def test_queue_at_max_briefly_not_degraded(self):
        """Queue at max for < stall threshold → NOT degraded from queue alone."""
        now = time.time()
        # queue_at_max_since is just 1 second ago; threshold is 5s
        state = _healthy_state(
            queue_depth       = 100,
            queue_at_max_since = now - 1.0,   # only 1 second
        )
        thresh = _make_thresholds(degraded_queue_stall_sec=5.0, queue_max_capacity=100)
        mode, reasons = compute(state, thresh, now=now)
        self.assertNotIn("queue_stall", reasons,
                         "Queue stall < threshold must not cause DEGRADED")

    def test_queue_stall_past_threshold_gives_degraded(self):
        """Queue at max for > stall threshold → DEGRADED with 'queue_stall'."""
        now = time.time()
        state = _healthy_state(
            queue_depth        = 100,
            queue_at_max_since = now - 10.0,   # 10 seconds — past 5s threshold
        )
        thresh = _make_thresholds(degraded_queue_stall_sec=5.0, queue_max_capacity=100)
        mode, reasons = compute(state, thresh, now=now)
        self.assertEqual(mode, "DEGRADED")
        self.assertIn("queue_stall", reasons)

    def test_report_queue_depth_tracks_stall(self):
        """report_queue_depth() at max sets queue_at_max_since; below max clears it."""
        hm = HealthMonitor(thresholds_yaml=None)
        hm._thresholds.queue_max_capacity = 10
        hm.report_queue_depth(10)   # at max
        self.assertIsNotNone(hm._queue_at_max_since)
        hm.report_queue_depth(5)    # below max
        self.assertIsNone(hm._queue_at_max_since)


# ---------------------------------------------------------------------------
# Test 8 — Signal FSM OFFLINE failsafe sequence (never skips clearance)
# ---------------------------------------------------------------------------

class TestSignalFSMOfflineSequence(unittest.TestCase):

    def _make_sm(self, green_min=2.0, yellow=2.0, all_red=2.0) -> SignalStateMachine:
        return SignalStateMachine(
            green_min_sec = green_min,
            yellow_sec    = yellow,
            all_red_sec   = all_red,
            initial_road  = 1,
        )

    def test_offline_mid_green_goes_through_full_sequence(self):
        """OFFLINE signal mid-GREEN drives: GREEN → YELLOW → ALL_RED → FLASHING_RED.
        It must NEVER jump directly from GREEN to FLASHING_RED_FAILSAFE.
        """
        sm = self._make_sm(green_min=2.0, yellow=2.0, all_red=2.0)
        self.assertEqual(sm.state, GREEN)

        # Satisfy green_min, then request transition
        now = 0.0
        now += 2.0
        sm.tick(now, "NORMAL")
        sm.request_transition(2, now)

        # First OFFLINE tick — sets pending_failsafe, but FSM is in GREEN
        # and must still go through YELLOW → ALL_RED before failsafe
        sm.tick(now, "OFFLINE")
        self.assertEqual(sm.state, YELLOW,
                         "After OFFLINE in GREEN, must enter YELLOW first (not failsafe)")

        # Tick through YELLOW
        now += 2.0
        sm.tick(now, "OFFLINE")
        self.assertEqual(sm.state, ALL_RED_CLEARANCE,
                         "After yellow_ticks, must be in ALL_RED_CLEARANCE")

        # Tick through ALL_RED → now enter failsafe
        now += 2.0
        sm.tick(now, "OFFLINE")
        self.assertEqual(sm.state, FLASHING_RED_FAILSAFE,
                         "After all_red_ticks with pending_failsafe, must enter FLASHING_RED_FAILSAFE")

    def test_request_transition_ignored_in_failsafe(self):
        """request_transition() must return False and be ignored in FLASHING_RED_FAILSAFE."""
        sm = self._make_sm(green_min=1.0, yellow=1.0, all_red=1.0)
        now = 0.0
        sm.request_transition(2, now)
        # Drive quickly to failsafe
        now += 2.0
        sm.tick(now, "OFFLINE") # YELLOW
        now += 2.0
        sm.tick(now, "OFFLINE") # ALL_RED
        now += 2.0
        sm.tick(now, "OFFLINE") # FLASHING_RED
        self.assertEqual(sm.state, FLASHING_RED_FAILSAFE)

        result = sm.request_transition(3, now)
        self.assertFalse(result, "request_transition should return False in failsafe")

    def test_recovery_goes_through_all_red_not_straight_to_green(self):
        """Health recovery: FLASHING_RED → ALL_RED_CLEARANCE → GREEN (not direct)."""
        sm = self._make_sm(green_min=1.0, yellow=1.0, all_red=2.0)
        now = 0.0
        sm.request_transition(2, now)
        # Drive to failsafe
        now += 2.0
        sm.tick(now, "OFFLINE") # YELLOW
        now += 2.0
        sm.tick(now, "OFFLINE") # ALL_RED
        now += 2.0
        sm.tick(now, "OFFLINE") # FLASHING_RED
        self.assertEqual(sm.state, FLASHING_RED_FAILSAFE)

        # First NORMAL tick — enters ALL_RED_CLEARANCE (not GREEN)
        now += 1.0
        sm.tick(now, "NORMAL")
        self.assertEqual(sm.state, ALL_RED_CLEARANCE,
                         "Recovery from failsafe must go through ALL_RED_CLEARANCE first")

        # After all_red_sec → GREEN
        now += 2.0
        sm.tick(now, "NORMAL")
        self.assertEqual(sm.state, GREEN,
                         "After ALL_RED_CLEARANCE, should recover to GREEN")


# ---------------------------------------------------------------------------
# Test 9 — Main loop DEGRADED uses round-robin; decision_store handles decisions
# ---------------------------------------------------------------------------

class TestMainLoopDegradedFallback(unittest.TestCase):

    def _make_degraded_monitor(self):
        """Return a mock HealthMonitor whose get_snapshot() returns DEGRADED."""
        snap      = MagicMock()
        snap.system_mode = "DEGRADED"
        hm        = MagicMock()
        hm.get_snapshot.return_value = snap
        return hm

    def test_degraded_mode_does_not_use_decision_store(self):
        """When system_mode==DEGRADED, decision store must be bypassed."""
        from control.main_loop import control_loop
        from control.clock import SimulationClock
        sm = MagicMock()
        sm.state = GREEN
        hm = self._make_degraded_monitor()
        ds = MagicMock()
        ds.get_latest.return_value = (None, True)
        clock = SimulationClock()
        
        # Will run once and exit
        run_state = [True, False]

        control_loop(clock=clock, decision_store=ds, health_monitor=hm, signal_controller=sm, system_running=lambda: run_state.pop(0), sleep_fn=lambda x: None)

        # get_latest should be called, but the decision is ignored (request_transition gets round robin)
        sm.request_transition.assert_called_with(1, 0.0, reason='DEGRADED mode')

    def test_normal_mode_calls_decision_store(self):
        """NORMAL: decision_store.get_latest() MUST be applied."""
        from control.main_loop import control_loop
        from control.clock import SimulationClock
        snap             = MagicMock()
        snap.system_mode = "NORMAL"
        hm               = MagicMock()
        hm.get_snapshot.return_value = snap

        sm = MagicMock()
        sm.state = GREEN
        ds = MagicMock()
        
        dec = MagicMock()
        dec.selected_road = 3
        dec.decision_reason = "Test"
        ds.get_latest.return_value = (dec, False)
        
        clock = SimulationClock()
        run_state = [True, False]

        control_loop(clock=clock, decision_store=ds, health_monitor=hm, signal_controller=sm, system_running=lambda: run_state.pop(0), sleep_fn=lambda x: None)

        ds.get_latest.assert_called_once()
        sm.request_transition.assert_called_with(3, 0.0, reason='Test')


# ---------------------------------------------------------------------------
# Test 10 — system_mode single-source-of-truth structural check
# ---------------------------------------------------------------------------

class TestSystemModeSingleSourceOfTruth(unittest.TestCase):

    def test_system_mode_not_computed_outside_get_snapshot(self):
        """Grep-style check: system_mode computation must not appear in main_loop
        or signal_state_machine source files (they only consume the mode string).
        """
        import inspect
        import control.main_loop as ml
        import control.signal_state_machine as ssm

        for module, name in [(ml, "main_loop"), (ssm, "signal_state_machine")]:
            src = inspect.getsource(module)
            # These strings would indicate re-derivation of system_mode
            forbidden_patterns = [
                "OFFLINE if",
                "EMERGENCY if",
                "DEGRADED if",
                "compute_mode",
                "_compute_mode",
                "mode_manager.compute",
            ]
            for pat in forbidden_patterns:
                self.assertNotIn(
                    pat, src,
                    f"'{pat}' found in {name}.py — system_mode may only be "
                    f"computed in HealthMonitor.get_snapshot()"
                )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
