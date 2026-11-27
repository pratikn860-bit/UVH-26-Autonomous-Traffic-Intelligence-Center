"""
tests/test_subthreshold_hint_cooldown.py
========================================
Focused regression suite for the bounded sub-threshold hint filtering fix in
VideoPipeline._inference_loop(), covering:
- Candidate hint (0.15 <= score < 0.60) single-probe promotion
- Six-turn per-road cooldown after an unconfirmed probe fails
- Immediate cooldown bypass on qualifying detections (>= 0.60)
- Immediate bypass and retention on active unconfirmed tracks
- 3-of-5 confirmation, Tier 0 (1.20s) starvation protection, traffic scheduling,
  emergency recovery, round-robin fairness, and locked constant preservation
"""

from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs.constants import ALL_RED_CLEARANCE_SEC, MIN_EMERGENCY_CONFIDENCE, YELLOW_SEC
from control.clock import SimulationClock
from control.decision_store import DecisionStore
from control.signal_state_machine import ALL_RED_CLEARANCE, GREEN, SignalStateMachine, YELLOW
from control.video_pipeline import VideoPipeline, is_valid_emergency_candidate_detection
from detection.dual import MAX_EMERGENCY_BOX_AREA_RATIO, is_valid_emergency_candidate
from schemas.contracts import Detection, EMERGENCY_CATEGORY_MAPPING
from system_health.health_monitor import HealthMonitor, NullHealthMonitor
from tracking.emergency_tracker import EmergencyTracker


class _ScriptedDetector:
    """Thread-safe scripted detector recording calls per road and traffic skips."""

    def __init__(self, script_fn):
        self._script_fn = script_fn
        self.last_emergency_ran = True
        self.last_emergency_success = True
        self._turns = {1: 0, 2: 0, 3: 0, 4: 0}
        self.calls = []
        self._lock = threading.Lock()

    def detect(self, frame, road_id=None, skip_traffic=False):
        with self._lock:
            self._turns[road_id] = self._turns.get(road_id, 0) + 1
            t = self._turns[road_id]
            self.calls.append((road_id, t, skip_traffic))
        return self._script_fn(road_id, t, skip_traffic)


def _step_road(pipe: VideoPipeline, store: DecisionStore, rid: int, ts: float, idx: int) -> None:
    before = pipe._road_turn_counts.get(rid, 0)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    pipe.frame_buffers[rid].push(frame, ts, idx)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        latest, _ = store.get_latest(ts)
        if pipe._road_turn_counts.get(rid, 0) > before and latest is not None and latest.timestamp >= ts:
            return
        time.sleep(0.002)
    raise AssertionError(f"Road {rid} turn or decision publication stalled at ts={ts}")


def _make_single_road_pipe(detector, traffic_cadence: int = 4, fsm: SignalStateMachine | None = None):
    clock = SimulationClock(10.0)
    store = DecisionStore(ttl_sec=60.0)
    pipe = VideoPipeline(
        video_paths={2: "dummy_r2"},
        clock=clock,
        decision_store=store,
        health_monitor=NullHealthMonitor(),
        detector=detector,
        roads_yaml="configs/roads.yaml",
        signal_controller=fsm,
        emergency_candidate_burst_enabled=True,
        traffic_cadence=traffic_cadence,
    )
    return clock, store, pipe


def test_subthreshold_hint_single_probe_then_six_turn_cooldown_and_traffic_resumes():
    """Verify:
    - Turn 1 sub-threshold hit (0.35 >= 0.15) arms 1 immediate verification probe.
    - Turn 2 probe fails (<0.60, no active unconfirmed track) -> removes road from active burst
      and activates 6-turn cooldown (turns 3..8).
    - During turns 3..8, repeated 0.35 hints do not re-arm candidate burst and traffic cadence runs normally.
    - Turn 9 (after 6 cooldown turns) permits 1 verification probe again.
    """
    snapshots = []

    def script(rid, turn, skip_traffic):
        return [{"bbox": [20, 20, 90, 90], "category_id": 100, "score": 0.35, "source": "emergency_v1", "emergency": True}]

    det = _ScriptedDetector(script)
    clock, store, pipe = _make_single_road_pipe(det, traffic_cadence=4)
    assert is_valid_emergency_candidate_detection(
        Detection(bbox=[20, 20, 90, 90], category_id=100, score=0.15, source="emergency_v1", emergency=True)
    ) is True

    pipe.is_running = True
    inf = threading.Thread(target=pipe._inference_loop, daemon=True)
    inf.start()
    try:
        for turn in range(1, 10):
            clock.set(10.0 + turn * 0.1)
            _step_road(pipe, store, 2, clock.now(), turn)
            with pipe._candidate_lock:
                snapshots.append(
                    (
                        turn,
                        2 in pipe._active_emergency_candidate_roads,
                        pipe._unverified_hint_pending.get(2),
                        pipe._hint_cooldown_until_turn.get(2),
                        det.calls[-1][2],  # skip_traffic
                    )
                )
    finally:
        pipe.is_running = False
        inf.join(timeout=2.0)

    # Turn 1: initial sub-threshold hint -> pending probe=True, active candidate=True
    assert snapshots[0][1] is True and snapshots[0][2] is True and snapshots[0][3] == 0
    # Turn 2: probe ran with skip_traffic=True, failed -> active=False, pending=False, cooldown=2+6=8
    assert snapshots[1][4] is True
    assert snapshots[1][1] is False and snapshots[1][2] is False and snapshots[1][3] == 8
    # Turns 3..8 (6 full turns): stays inactive during cooldown, and traffic cadence turns 4 & 8 run (skip_traffic=False)
    for t_idx in range(2, 8):
        turn_num, active, pending, until, skip_t = snapshots[t_idx]
        assert active is False, f"Turn {turn_num} wrongly activated candidate during cooldown"
        assert pending is False
        assert until == 8
        assert skip_t is (turn_num % 4 != 0), f"Turn {turn_num} expected skip_traffic={turn_num % 4 != 0}, got {skip_t}"
    # Turn 9 (cooldown expired): re-arms 1 verification probe
    assert snapshots[8][1] is True and snapshots[8][2] is True
    assert len(pipe._active_emergency_events) == 0


def test_qualifying_detection_bypasses_cooldown_immediately_and_confirms():
    """While inside the 6-turn cooldown window, a >=0.60 detection must bypass cooldown immediately and confirm in 3 hits."""
    def script(rid, turn, skip_traffic):
        if turn in (1, 2):
            return [{"bbox": [20, 20, 90, 90], "category_id": 100, "score": 0.35, "source": "emergency_v1", "emergency": True}]
        if turn in (4, 5, 6):
            return [{"bbox": [20, 20, 90, 90], "category_id": 100, "score": 0.85, "source": "emergency_v1", "emergency": True}]
        return []

    det = _ScriptedDetector(script)
    clock, store, pipe = _make_single_road_pipe(det, traffic_cadence=4)
    pipe.is_running = True
    inf = threading.Thread(target=pipe._inference_loop, daemon=True)
    inf.start()
    try:
        # Turns 1-2 enter cooldown; Turn 3 stays in cooldown
        for turn in (1, 2, 3):
            clock.set(10.0 + turn * 0.1)
            _step_road(pipe, store, 2, clock.now(), turn)
        assert pipe._hint_cooldown_until_turn[2] == 8
        assert 2 not in pipe._active_emergency_candidate_roads

        # Turn 4 (inside cooldown <=8!): >=0.60 bypasses cooldown immediately
        clock.set(10.4)
        _step_road(pipe, store, 2, 10.4, 4)
        assert pipe._hint_cooldown_until_turn[2] == 0
        assert 2 in pipe._active_emergency_candidate_roads
        assert pipe.process_workers[2].emergency_tracker.has_unconfirmed_tracks() is True

        # Turns 5 and 6 confirm APPROACHING (3-of-5)
        for turn in (5, 6):
            clock.set(10.0 + turn * 0.1)
            _step_road(pipe, store, 2, clock.now(), turn)
    finally:
        pipe.is_running = False
        inf.join(timeout=2.0)

    assert pipe.road_diagnostics[2]["confirmed_emergencies"] == 1
    assert any(ev.state == "APPROACHING" and ev.road_id == 2 for ev in pipe._active_emergency_events.values())
    assert 2 not in pipe._active_emergency_candidate_roads


def test_active_unconfirmed_track_bypasses_cooldown_across_subthreshold_dip():
    """An active unconfirmed track (after >=0.60) keeps candidate priority through a 0.40 dip and confirms in 3-of-5."""
    def script(rid, turn, skip_traffic):
        if turn in (1, 2):
            return [{"bbox": [20, 20, 90, 90], "category_id": 100, "score": 0.35, "source": "emergency_v1", "emergency": True}]
        if turn == 4:
            return [{"bbox": [20, 20, 90, 90], "category_id": 100, "score": 0.85, "source": "emergency_v1", "emergency": True}]
        if turn == 5:
            return [{"bbox": [20, 20, 90, 90], "category_id": 100, "score": 0.40, "source": "emergency_v1", "emergency": True}]
        if turn in (6, 7):
            return [{"bbox": [20, 20, 90, 90], "category_id": 100, "score": 0.85, "source": "emergency_v1", "emergency": True}]
        return []

    det = _ScriptedDetector(script)
    clock, store, pipe = _make_single_road_pipe(det, traffic_cadence=4)
    pipe.is_running = True
    inf = threading.Thread(target=pipe._inference_loop, daemon=True)
    inf.start()
    try:
        for turn in range(1, 8):
            clock.set(10.0 + turn * 0.1)
            _step_road(pipe, store, 2, clock.now(), turn)
            if turn == 5:
                assert 2 in pipe._active_emergency_candidate_roads
                assert pipe._hint_cooldown_until_turn[2] == 0
                assert pipe.process_workers[2].emergency_tracker.has_unconfirmed_tracks() is True
    finally:
        pipe.is_running = False
        inf.join(timeout=2.0)

    assert pipe.road_diagnostics[2]["confirmed_emergencies"] == 1
    assert det.calls[4][2] is True  # Turn 5 ran skip_traffic=True under active unconfirmed track


def test_locked_thresholds_starvation_fairness_and_emergency_recovery():
    """Confirm locked constants, Tier 0 (1.20s) starvation guard, round-robin fairness, and recovery stay intact."""
    assert EMERGENCY_CATEGORY_MAPPING[100] == "ambulance"
    assert EMERGENCY_CATEGORY_MAPPING[101] == "fire_engine"
    assert EMERGENCY_CATEGORY_MAPPING[102] == "police"
    assert is_valid_emergency_candidate({"bbox": [0, 0, 10, 10], "category_id": 100, "score": 0.15, "source": "emergency_v1", "emergency": True}) is True
    assert is_valid_emergency_candidate({"bbox": [0, 0, 10, 10], "category_id": 100, "score": 0.149, "source": "emergency_v1", "emergency": True}) is False
    assert MIN_EMERGENCY_CONFIDENCE == 0.60
    assert MAX_EMERGENCY_BOX_AREA_RATIO == 0.99
    assert YELLOW_SEC == 3.0
    assert ALL_RED_CLEARANCE_SEC == 2.0

    tracker = EmergencyTracker(road_id=4)
    assert (tracker.window_size, tracker.confirm_hits, tracker.cleared_age) == (5, 3, 10)

    fsm = SignalStateMachine(green_min_sec=15.0, green_max_sec=15.0, emergency_max_sec=30.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    assert fsm._yellow_sec == 3.0 and fsm._all_red_sec == 2.0

    clock = SimulationClock(0.0)
    store = DecisionStore(ttl_sec=60.0)
    det = _ScriptedDetector(lambda rid, turn, skip_traffic: [])
    pipe = VideoPipeline(
        video_paths={1: "d1", 2: "d2", 3: "d3", 4: "d4"},
        clock=clock,
        decision_store=store,
        health_monitor=HealthMonitor(),
        detector=det,
        roads_yaml="configs/roads.yaml",
        signal_controller=fsm,
        emergency_candidate_burst_enabled=True,
        traffic_cadence=4,
    )
    assert pipe._starvation_threshold_sec == 0.80
    assert pipe._hard_starvation_ceiling_sec == 1.20

    for r in (1, 2, 3, 4):
        pipe.frame_buffers[r].push("f", 10.0, 1)

    t = 10.0
    max_wait = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    for _ in range(4):
        c = pipe._select_next_road(t)
        pipe.frame_buffers[c].push("f", t, 2)
        t += 0.15

    # Continuous Tier 1 pressure on Road 4 must still obey Tier 0 (1.20s)
    for _ in range(40):
        for r in (1, 2, 3, 4):
            max_wait[r] = max(max_wait[r], t - pipe._road_scheduler_last_time[r])
        pipe._active_emergency_candidate_roads.add(4)
        c = pipe._select_next_road(t)
        pipe.frame_buffers[c].push("f", t, 3)
        t += 0.15
    assert max(max_wait.values()) < 1.80

    # Video loop reset clears per-road cooldown & probe flag cleanly
    pipe._unverified_hint_pending[4] = True
    pipe._hint_cooldown_until_turn[4] = 99
    pipe._on_video_loop(4, epoch=2)
    assert pipe._unverified_hint_pending[4] is False
    assert pipe._hint_cooldown_until_turn[4] == 0

    # Verify FSM transition to Road 4 preemption and clean recovery back to normal signal
    assert fsm.request_transition(4, now=1.0, reason="EMERGENCY_PREEMPTION") is True
    assert fsm.tick(1.0, "EMERGENCY") == YELLOW
    assert fsm.tick(3.9, "EMERGENCY") == YELLOW
    assert fsm.tick(4.0, "EMERGENCY") == ALL_RED_CLEARANCE
    assert fsm.tick(5.9, "EMERGENCY") == ALL_RED_CLEARANCE
    assert fsm.tick(6.0, "EMERGENCY") == GREEN and fsm.active_road == 4
    # Emergency recovery back to normal round-robin road 2 once emergency ends
    assert fsm.request_transition(2, now=21.0, reason="NORMAL_PRIORITY") is True
    assert fsm.tick(21.0, "NORMAL") == YELLOW
    assert fsm.tick(24.0, "NORMAL") == ALL_RED_CLEARANCE
    assert fsm.tick(26.0, "NORMAL") == GREEN and fsm.active_road == 2
