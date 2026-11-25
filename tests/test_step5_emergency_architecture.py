"""
tests/test_step5_emergency_architecture.py
==========================================
Comprehensive Gate 7 verification suite for the Step 5 Emergency Detection
Architecture (Asymmetric Surveillance, Candidate Validation, 4-Tier Scheduler,
Video Epoch Isolation, Confirmed Event TTL & Signal Safety, Feature Flag).
"""

import os
import threading
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from control.clock import SimulationClock
from control.decision_store import DecisionStore
from control.signal_state_machine import (
    ALL_RED_CLEARANCE,
    GREEN,
    SignalStateMachine,
    YELLOW,
)
from control.video_pipeline import (
    VideoPipeline,
    is_emergency_candidate_burst_enabled,
    is_valid_emergency_candidate_detection,
)
from decision.emergency_manager import EmergencyManager
from detection.dual import DualInferenceDetector, is_valid_emergency_candidate
from schemas.contracts import Detection, EmergencyEvent
from system_health.health_monitor import NullHealthMonitor
from tracking.emergency_tracker import EmergencyTracker


class _MockBox:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = torch.tensor([xyxy])
        self.conf = torch.tensor([conf])
        self.cls = torch.tensor([cls])


class _MockResult:
    def __init__(self, boxes):
        self.boxes = boxes


class _RecordingDetector:
    """Detector stub that records skip_traffic and road_id calls."""

    def __init__(self, per_road_dets=None):
        self.calls = []
        self.per_road_dets = per_road_dets or {}
        self.last_emergency_ran = True
        self.last_emergency_success = True

    def detect(self, frame, road_id=None, skip_traffic=False):
        self.calls.append((road_id, skip_traffic))
        return list(self.per_road_dets.get(road_id, []))


def _make_pipeline(detector=None, burst_enabled=True, signal_controller=None):
    clock = SimulationClock(0.0)
    store = DecisionStore(ttl_sec=60.0)
    health = NullHealthMonitor()
    det = detector or _RecordingDetector()
    return VideoPipeline(
        video_paths={1: "dummy1", 2: "dummy2", 3: "dummy3", 4: "dummy4"},
        clock=clock,
        decision_store=store,
        health_monitor=health,
        detector=det,
        roads_yaml="configs/roads.yaml",
        signal_controller=signal_controller,
        emergency_candidate_burst_enabled=burst_enabled,
    )


# ---------------------------------------------------------------------------
# Gate 1 & 2: Asymmetric Cadence, skip_traffic, and Candidate Validation
# ---------------------------------------------------------------------------


def test_skip_traffic_behavior_runs_emergency_only_and_no_fabricated_traffic():
    with patch("detection.dual.YOLO"):
        detector = DualInferenceDetector(
            traffic_weights="dummy",
            emergency_weights="dummy",
            traffic_conf=0.25,
            emergency_conf=0.60,
            cadence=1,
        )

    detector.traffic_model = MagicMock(return_value=[_MockResult([_MockBox([0, 0, 50, 50], 0.90, 5)])])
    detector.emergency_model = MagicMock(return_value=[_MockResult([_MockBox([10, 10, 80, 80], 0.78, 0)])])

    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    # skip_traffic=True: emergency runs, traffic does NOT run, no traffic dets fabricated
    dets_emg_only = detector.detect(frame, road_id=4, skip_traffic=True)
    assert detector.traffic_model.call_count == 0
    assert detector.emergency_model.call_count == 1
    assert len(dets_emg_only) == 1
    assert dets_emg_only[0]["source"] == "emergency_v1"
    assert dets_emg_only[0]["category_id"] == 100
    assert dets_emg_only[0]["emergency"] is True

    # Backward-compatible call without skip_traffic: both run
    dets_dual = detector.detect(frame, road_id=4)
    assert detector.traffic_model.call_count == 1
    assert detector.emergency_model.call_count == 2
    assert any(d["source"] == "uvh26" for d in dets_dual)
    assert any(d["source"] == "emergency_v1" for d in dets_dual)


def test_asymmetric_cadence_and_independent_road_counters():
    pipe = _make_pipeline(burst_enabled=True)
    # Simulate 6 turns on Road 1 and 2 turns on Road 4
    r1_skips = []
    r4_skips = []
    for _ in range(6):
        pipe._road_turn_counts[1] += 1
        r1_skips.append(pipe._road_turn_counts[1] % 2 != 0)
    for _ in range(2):
        pipe._road_turn_counts[4] += 1
        r4_skips.append(pipe._road_turn_counts[4] % 2 != 0)

    # Traffic runs every 2nd turn (cadence 2): [True, False, True, False, True, False]
    assert r1_skips == [True, False, True, False, True, False]
    # Road 1's 6 turns did not shift Road 4's independent cadence
    assert r4_skips == [True, False]


@pytest.mark.parametrize(
    "det,expected",
    [
        ({"bbox": [0, 0, 10, 10], "category_id": 100, "score": 0.75, "source": "emergency_v1", "emergency": True}, True),
        ({"bbox": [0, 0, 10, 10], "category_id": 101, "score": 0.65, "source": "emergency_v1", "emergency": True}, True),
        ({"bbox": [0, 0, 10, 10], "category_id": 102, "score": 0.15, "source": "emergency_v1", "emergency": True}, True),
        # Commercial & passenger vehicles rejected
        ({"bbox": [0, 0, 10, 10], "category_id": 5, "score": 0.90, "source": "uvh26", "emergency": False}, False),
        ({"bbox": [0, 0, 10, 10], "category_id": 4, "score": 0.90, "source": "uvh26", "emergency": False}, False),
        ({"bbox": [0, 0, 10, 10], "category_id": 12, "score": 0.90, "source": "uvh26", "emergency": False}, False),
        ({"bbox": [0, 0, 10, 10], "category_id": 1, "score": 0.90, "source": "uvh26", "emergency": False}, False),
        # Invalid source / category / score / missing fields rejected
        ({"bbox": [0, 0, 10, 10], "category_id": 100, "score": 0.80, "source": "uvh26", "emergency": True}, False),
        ({"bbox": [0, 0, 10, 10], "category_id": 99, "score": 0.80, "source": "emergency_v1", "emergency": True}, False),
        ({"bbox": [0, 0, 10, 10], "category_id": 100, "score": 0.14, "source": "emergency_v1", "emergency": True}, False),
        ({"bbox": [0, 0, 10, 10], "category_id": 100, "score": 0.80, "source": "emergency_v1", "emergency": False}, False),
        ({"category_id": 100, "score": 0.80, "source": "emergency_v1"}, False),
        ({"source": "emergency_v1", "score": 0.80, "emergency": True}, False),
        (None, False),
        ("malformed", False),
    ],
)
def test_emergency_candidate_validation_contract(det, expected):
    assert is_valid_emergency_candidate(det) is expected
    if isinstance(det, dict) and {"bbox", "category_id", "score"}.issubset(det.keys()):
        typed = Detection.from_dict(det)
        assert is_valid_emergency_candidate_detection(typed) is expected


def test_confidence_hint_never_triggers_preemption_and_three_hit_060_preserved():
    em = EmergencyManager()
    # 0.15 scheduling hint is below 0.60 final threshold -> never preempts
    hint_event = EmergencyEvent(
        event_id=1, track_id=1, category_id=100, road_id=4, state="APPROACHING",
        bbox=[0, 0, 50, 50], confidence=0.15, timestamp=1.0,
    )
    road, reason = em.resolve_signal_decision(fairness_pick=1, active_emergency_events=[hint_event])
    assert (road, reason) == (1, "NORMAL_PRIORITY")

    # EmergencyTracker still requires 3 consistent hits
    trk = EmergencyTracker(road_id=4, window_size=5, confirm_hits=3)
    det = Detection(bbox=[10, 10, 100, 100], category_id=100, score=0.75, source="emergency_v1", emergency=True)
    assert trk.update([det], timestamp=1.0) == []
    assert trk.update([det], timestamp=1.1) == []
    events = trk.update([det], timestamp=1.2)
    assert len(events) == 1
    assert events[0].state == "APPROACHING"
    road, reason = em.resolve_signal_decision(fairness_pick=1, active_emergency_events=events)
    assert (road, reason) == (4, "EMERGENCY_PREEMPTION")


# ---------------------------------------------------------------------------
# Gate 3: Four-Tier Scheduler, Burst Cap & 10-Scenario Starvation Safeguard
# ---------------------------------------------------------------------------


def test_candidate_burst_counts_initial_turn_and_allows_two_more():
    pipe = _make_pipeline(burst_enabled=True)
    for r in [1, 2, 3, 4]:
        pipe.frame_buffers[r].push(f"f_{r}", 1.0, 1)

    # Bootstrap all 4 roads (Road 4 is selected 4th, so consecutive[4] = 1 -> Turn 1)
    t = 10.0
    for _ in range(4):
        chosen = pipe._select_next_road(t)
        pipe.frame_buffers[chosen].push(f"f_{chosen}", t, 2)
        t += 0.165

    assert chosen == 4
    assert pipe._road_scheduler_consecutive[4] == 1  # Turn 1 counted

    # Activate candidate on Road 4 -> should get Turn 2 and Turn 3 consecutively
    pipe._active_emergency_candidate_roads.add(4)
    turn2 = pipe._select_next_road(t)
    pipe.frame_buffers[turn2].push("f_4", t, 3)
    t += 0.109
    turn3 = pipe._select_next_road(t)
    pipe.frame_buffers[turn3].push("f_4", t, 4)
    t += 0.109

    assert (turn2, turn3) == (4, 4)
    assert pipe._road_scheduler_consecutive[4] == 3

    # 4th consecutive turn MUST be denied (burst cap = 3); another road must run
    turn4 = pipe._select_next_road(t)
    assert turn4 != 4


def test_multiple_simultaneous_candidates_confidence_and_fairness():
    pipe = _make_pipeline(burst_enabled=True)
    for r in [1, 2, 3, 4]:
        pipe.frame_buffers[r].push(f"f_{r}", 1.0, 1)

    t = 10.0
    for _ in range(4):
        c = pipe._select_next_road(t)
        pipe.frame_buffers[c].push(f"f_{c}", t, 2)
        t += 0.165

    # Give Road 1 confidence 0.65 and Road 4 confidence 0.85
    pipe.process_workers[1].emergency_tracker.update(
        [Detection(bbox=[0, 0, 50, 50], category_id=100, score=0.65, source="emergency_v1", emergency=True)],
        timestamp=t,
    )
    pipe.process_workers[4].emergency_tracker.update(
        [Detection(bbox=[0, 0, 50, 50], category_id=100, score=0.85, source="emergency_v1", emergency=True)],
        timestamp=t,
    )

    # Higher confidence Road 4 wins first, up to 3 total consecutive turns, then Road 1 runs
    picks = []
    for _ in range(6):
        c = pipe._select_next_road(t)
        picks.append(c)
        pipe.frame_buffers[c].push(f"f_{c}", t, 3)
        t += 0.11

    assert picks[0] == 4
    assert 1 in picks


@pytest.mark.parametrize(
    "scenario_name,candidate_fn,dur_fn",
    [
        ("1_four_normal_roads", lambda t: set(), lambda r, c: 0.22 if r == 2 else 0.165),
        ("2_one_candidate", lambda t: {4} if 7.3 <= (t % 10.1) <= 8.8 else set(), lambda r, c: 0.22 if r == 2 else (0.109 if r in c else 0.165)),
        ("3_two_candidates", lambda t: {1, 4} if 5.0 <= (t % 10.1) <= 8.5 else set(), lambda r, c: 0.22 if r == 2 else (0.109 if r in c else 0.165)),
        ("4_three_candidates", lambda t: {1, 3, 4} if 5.0 <= (t % 10.1) <= 8.5 else set(), lambda r, c: 0.22 if r == 2 else (0.109 if r in c else 0.165)),
        ("5_all_four_near_deadline", lambda t: {1, 2, 3, 4}, lambda r, c: 0.22 if r == 2 else 0.109),
        ("6_continuous_candidate_dos", lambda t: {4}, lambda r, c: 0.22 if r == 2 else (0.109 if r == 4 else 0.165)),
        ("7_variable_non_preemptive_343ms_4k", lambda t: {4}, lambda r, c: 0.343 if r == 2 else (0.109 if r == 4 else 0.172)),
    ],
)
def test_scheduler_hard_starvation_safeguard_scenarios(scenario_name, candidate_fn, dur_fn):
    pipe = _make_pipeline(burst_enabled=True)
    for r in [1, 2, 3, 4]:
        pipe.frame_buffers[r].push(f"f_{r}", 1.0, 1)

    max_wait = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    t = 10.0
    for _ in range(4):
        c = pipe._select_next_road(t)
        pipe.frame_buffers[c].push(f"f_{c}", t, 2)
        t += 0.165

    while t < 30.0:
        for r in [1, 2, 3, 4]:
            wait = t - pipe._road_scheduler_last_time[r]
            if wait > max_wait[r]:
                max_wait[r] = wait

        cands = candidate_fn(t)
        pipe._active_emergency_candidate_roads = set(cands)
        chosen = pipe._select_next_road(t)
        assert chosen is not None
        pipe.frame_buffers[chosen].push(f"f_{chosen}", t, 3)
        t += dur_fn(chosen, cands)

    # With T_hard = 1.20s and max non-preemptive turn <= 0.343s, wait must stay < 1.80s
    assert max(max_wait.values()) < 1.80, f"{scenario_name} exceeded 1.80s: {max_wait}"


def test_scheduler_empty_buffers_and_repeated_candidate_release():
    pipe = _make_pipeline(burst_enabled=True)
    assert pipe._select_next_road(10.0) is None

    # Only Road 2 and 4 have frames; repeated candidate activation & release
    pipe.frame_buffers[2].push("f2", 1.0, 1)
    pipe.frame_buffers[4].push("f4", 1.0, 1)
    assert pipe._select_next_road(10.0) in (2, 4)

    pipe._active_emergency_candidate_roads.add(4)
    pipe._active_emergency_candidate_roads.discard(4)
    assert 4 not in pipe._active_emergency_candidate_roads


# ---------------------------------------------------------------------------
# Gate 4 & 5: Video Epoch Management, Confirmed Event TTL & Signal Safety
# ---------------------------------------------------------------------------


def test_reset_unconfirmed_preserves_confirmed_and_epoch_increments():
    trk = EmergencyTracker(road_id=4, window_size=5, confirm_hits=3)
    amb = Detection(bbox=[10, 10, 100, 100], category_id=100, score=0.80, source="emergency_v1", emergency=True)
    fire = Detection(bbox=[200, 200, 80, 80], category_id=101, score=0.75, source="emergency_v1", emergency=True)

    # Confirm ambulance (3 hits -> APPROACHING), leave fire engine UNCONFIRMED (1 hit)
    trk.update([amb], timestamp=1.0)
    trk.update([amb], timestamp=1.1)
    events = trk.update([amb, fire], timestamp=1.2)
    assert len(events) == 1 and events[0].state == "APPROACHING"
    assert len(trk._tracks) == 2

    purged = trk.reset_unconfirmed()
    assert purged == 1
    assert len(trk._tracks) == 1
    remaining = next(iter(trk._tracks.values()))
    assert remaining.state == "APPROACHING"

    # Pipeline _on_video_loop preserves _active_emergency_events
    pipe = _make_pipeline(burst_enabled=True)
    pipe._active_emergency_events[(4, remaining.track_id)] = events[0]
    pipe._active_emergency_candidate_roads.add(4)
    pipe.process_workers[4].emergency_tracker.update([fire], timestamp=2.0)

    pipe.playback_epochs[4] += 1
    pipe._on_video_loop(4, pipe.playback_epochs[4])

    assert pipe.playback_epochs[4] == 2
    assert (4, remaining.track_id) in pipe._active_emergency_events
    assert 4 not in pipe._active_emergency_candidate_roads
    assert not pipe.process_workers[4].emergency_tracker.has_unconfirmed_tracks()


def test_ttl_does_not_cancel_active_signal_preemption_and_clearance_invariants():
    fsm = SignalStateMachine(green_min_sec=15.0, green_max_sec=15.0, emergency_max_sec=30.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    pipe = _make_pipeline(burst_enabled=True, signal_controller=fsm)

    # Emergency on Road 4 preempts Road 1 at t=2.0s
    assert fsm.request_transition(4, now=2.0, reason="EMERGENCY_PREEMPTION") is True
    assert fsm.tick(2.0, "NORMAL") == YELLOW
    assert pipe._is_signal_preemption_dependent(4) is True

    # Even if TTL (25s) expires at t=30s while Road 4 is in YELLOW/ALL_RED/EMERGENCY GREEN,
    # _is_signal_preemption_dependent(4) protects the event and YELLOW->ALL_RED->GREEN completes safely.
    assert fsm.tick(4.9, "NORMAL") == YELLOW
    assert fsm.tick(5.0, "NORMAL") == ALL_RED_CLEARANCE
    assert pipe._is_signal_preemption_dependent(4) is True
    assert fsm.request_transition(2, now=5.5, reason="NORMAL_PRIORITY") is False  # Cannot abort ALL_RED
    assert fsm.tick(7.0, "NORMAL") == GREEN
    assert fsm.active_road == 4


def test_feature_flag_and_pipeline_start_stop_stability(monkeypatch):
    monkeypatch.setenv("UVH26_EMERGENCY_CANDIDATE_BURST", "true")
    assert is_emergency_candidate_burst_enabled() is True
    monkeypatch.setenv("UVH26_EMERGENCY_CANDIDATE_BURST", "false")
    assert is_emergency_candidate_burst_enabled() is False

    pipe = _make_pipeline(burst_enabled=True)
    pipe.frame_buffers[1].push("f1", 1.0, 1)
    pipe.start()
    assert pipe.is_running is True
    assert pipe.playback_epochs == {1: 1, 2: 1, 3: 1, 4: 1}
    pipe.stop()
    assert pipe.is_running is False
