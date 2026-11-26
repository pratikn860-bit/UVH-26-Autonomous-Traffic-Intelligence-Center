"""
tests/test_step12_emergency_detection_pipeline.py
=================================================
Step 12 emergency detection pipeline regression tests:
- All 4 roads receive emergency inference opportunities regardless of active GREEN road
- Canonical class mapping (100=Ambulance, 101=Fire Engine, 102=Police Vehicle)
- Candidate threshold (0.15), confirmation threshold (0.60), 3-of-5 rule, 2-of-5 non-confirm
- Geometric bounding-box area ratio guard (<=0.99 accept, >0.99 reject)
- Confirmed tracks reach EmergencyManager without fabricating artificial events
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs.constants import MIN_EMERGENCY_CONFIDENCE
from control.clock import SimulationClock
from control.decision_store import DecisionStore
from control.signal_state_machine import SignalStateMachine
from control.video_pipeline import VideoPipeline
from decision.emergency_manager import EmergencyManager
from detection.dual import MAX_EMERGENCY_BOX_AREA_RATIO, is_valid_emergency_geometry
from schemas.contracts import Detection, EMERGENCY_CATEGORY_MAPPING, get_emergency_category_name
from system_health.health_monitor import HealthMonitor
from tracking.emergency_tracker import EmergencyTracker


def test_class_mapping_and_locked_thresholds():
    assert EMERGENCY_CATEGORY_MAPPING[100] == "ambulance"
    assert EMERGENCY_CATEGORY_MAPPING[101] == "fire_engine"
    assert EMERGENCY_CATEGORY_MAPPING[102] == "police"
    assert get_emergency_category_name(100) == "ambulance"
    assert MIN_EMERGENCY_CONFIDENCE == 0.60
    assert MAX_EMERGENCY_BOX_AREA_RATIO == 0.99


def test_all_four_roads_receive_inference_opportunities_regardless_of_active_green():
    clock = SimulationClock(10.0)
    store = DecisionStore()
    health = HealthMonitor()
    fsm = SignalStateMachine(15.0, 15.0, 30.0, 3.0, 2.0, initial_road=1)
    pipe = VideoPipeline(
        video_paths={1: "uploads/road1.mp4", 2: "uploads/road2.mp4", 3: "uploads/road3.mp4", 4: "uploads/road4.mp4"},
        clock=clock,
        decision_store=store,
        health_monitor=health,
        detector=object(),
        roads_yaml="configs/roads.yaml",
        signal_controller=fsm,
        emergency_candidate_burst_enabled=True,
    )
    for rid in (1, 2, 3, 4):
        pipe.frame_buffers[rid].push(None, 10.0, 1)

    selected = []
    t = 10.0
    for _ in range(4):
        t += 0.1
        r = pipe._select_next_road(t)
        assert r is not None
        selected.append(r)
        pipe.frame_buffers[r].push(None, t, 2)
    assert set(selected) == {1, 2, 3, 4}


def test_three_of_five_confirms_and_two_of_five_does_not_confirm():
    tracker = EmergencyTracker(road_id=4)
    # 2 qualifying hits + 3 misses -> must NOT confirm
    for i in range(5):
        dets = [Detection(bbox=[20, 100, 200, 180], score=0.85, category_id=100, source="emergency_v1")] if i < 2 else []
        evts = tracker.update(dets, timestamp=float(i))
        assert not any(e.state == "APPROACHING" for e in evts)

    # 3 qualifying hits within 5 observations -> confirms APPROACHING and reaches EmergencyManager
    confirmed = []
    for i in range(5, 8):
        evts = tracker.update(
            [Detection(bbox=[20, 100, 200, 180], score=0.85, category_id=100, source="emergency_v1")],
            timestamp=float(i),
        )
        confirmed.extend(e for e in evts if e.state == "APPROACHING")
    assert len(confirmed) == 1
    mgr = EmergencyManager()
    chosen, reason = mgr.resolve_signal_decision(fairness_pick=1, active_emergency_events=confirmed)
    assert (chosen, reason) == (4, "EMERGENCY_PREEMPTION")


def test_geometric_guard_boundary_and_no_artificial_event_on_empty_frames():
    assert is_valid_emergency_geometry({"bbox": [0, 0, 470, 864], "category_id": 100, "score": 0.8}, 480, 864) is True
    assert is_valid_emergency_geometry({"bbox": [0, 0, 638, 360], "category_id": 102, "score": 0.8}, 640, 360) is False

    tracker = EmergencyTracker(road_id=1)
    for i in range(10):
        assert tracker.update([], timestamp=float(i)) == []
