"""
tests/test_emergency_detection_and_classification_regression.py
===============================================================
Comprehensive regression tests for UVH-26 Emergency Detection & Classification Fixes.

Covers all 12 Phase 6 requirements:
1. Ambulance class mapping.
2. Fire Engine class mapping.
3. Police Vehicle class mapping.
4. Incorrect/unknown class ID handling.
5. Emergency detector startup.
6. Emergency inference on all four roads.
7. STOP and START restart behaviour.
8. EmergencyTracker class consistency.
9. API emergency event serialization.
10. Dashboard emergency label consistency.
11. Emergency preemption.
12. Emergency recovery.
"""

import time
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from schemas.contracts import (
    RoadId, EmergencyEvent, Detection, Track, RoadState,
    EMERGENCY_CATEGORY_MAPPING, EMERGENCY_NAME_MAPPING,
    get_emergency_category_name, get_emergency_display_name,
)
from tracking.emergency_tracker import EmergencyTracker
from detection.dual import DualInferenceDetector
from decision.emergency_manager import EmergencyManager
from control.signal_state_machine import (
    SignalStateMachine, GREEN, YELLOW, ALL_RED_CLEARANCE,
)
from control.clock import SimulationClock
from control.decision_store import DecisionStore, TrafficDecision
from system_health.health_monitor import HealthMonitor, NullHealthMonitor
from control.video_pipeline import VideoPipeline, LatestFrameBuffer
from dashboard.api import build_dashboard_state, inject_dependencies


# ---------------------------------------------------------------------------
# 1. Ambulance Class Mapping
# ---------------------------------------------------------------------------
def test_ambulance_class_mapping():
    assert EMERGENCY_CATEGORY_MAPPING[100] == "ambulance"
    assert EMERGENCY_NAME_MAPPING[100] == "Ambulance"
    # Un-offset raw ID (0) and offset ID (100)
    assert get_emergency_category_name(0) == "ambulance"
    assert get_emergency_category_name(100) == "ambulance"
    assert get_emergency_display_name(0) == "Ambulance"
    assert get_emergency_display_name(100) == "Ambulance"


# ---------------------------------------------------------------------------
# 2. Fire Engine Class Mapping
# ---------------------------------------------------------------------------
def test_fire_engine_class_mapping():
    assert EMERGENCY_CATEGORY_MAPPING[101] == "fire_engine"
    assert EMERGENCY_NAME_MAPPING[101] == "Fire Engine"
    assert get_emergency_category_name(1) == "fire_engine"
    assert get_emergency_category_name(101) == "fire_engine"
    assert get_emergency_display_name(1) == "Fire Engine"
    assert get_emergency_display_name(101) == "Fire Engine"


# ---------------------------------------------------------------------------
# 3. Police Vehicle Class Mapping
# ---------------------------------------------------------------------------
def test_police_vehicle_class_mapping():
    assert EMERGENCY_CATEGORY_MAPPING[102] == "police"
    assert EMERGENCY_NAME_MAPPING[102] == "Police Vehicle"
    assert get_emergency_category_name(2) == "police"
    assert get_emergency_category_name(102) == "police"
    assert get_emergency_display_name(2) == "Police Vehicle"
    assert get_emergency_display_name(102) == "Police Vehicle"


# ---------------------------------------------------------------------------
# 4. Incorrect/Unknown Class ID Handling
# ---------------------------------------------------------------------------
def test_incorrect_unknown_class_id_handling():
    assert get_emergency_category_name(999) == "unknown_999"
    assert get_emergency_category_name(-1) == "unknown_-1"
    assert get_emergency_display_name(999) == "Unknown (999)"
    assert get_emergency_display_name(-1) == "Unknown (-1)"


# ---------------------------------------------------------------------------
# 5. Emergency Detector Startup
# ---------------------------------------------------------------------------
def test_emergency_detector_startup():
    from ultralytics import YOLO
    model = YOLO("weights/emergency/best.pt")
    # Verify authoritative model metadata
    assert len(model.names) == 3
    assert model.names[0] == "Ambulance"
    assert model.names[1] == "Fire Engine"
    assert model.names[2] == "Police Vehicle"


# ---------------------------------------------------------------------------
# 6. Emergency Inference on All Four Roads
# ---------------------------------------------------------------------------
def test_emergency_inference_on_all_four_roads():
    with patch("detection.dual.YOLO") as MockYOLO:
        detector = DualInferenceDetector(
            traffic_weights="dummy_traffic.pt",
            emergency_weights="dummy_emergency.pt",
            traffic_conf=0.25,
            emergency_conf=0.6,
        )
    detector.traffic_model = MagicMock(return_value=[MagicMock(boxes=[])])
    detector.emergency_model = MagicMock(return_value=[MagicMock(boxes=[])])

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Feed frames road by road. Each road should run emergency inference on its 5th frame
    for r in [1, 2, 3, 4]:
        for f in range(1, 5):
            detector.detect(frame, road_id=r)
            assert detector.last_emergency_ran is False, f"Road {r} frame {f} should not evaluate emergency"
        detector.detect(frame, road_id=r)
        assert detector.last_emergency_ran is True, f"Road {r} frame 5 MUST evaluate emergency inference"

    assert detector.emergency_model.call_count == 4


# ---------------------------------------------------------------------------
# 7. STOP and START Restart Behaviour
# ---------------------------------------------------------------------------
def test_stop_and_start_restart_behaviour():
    clock = SimulationClock(0.0)
    store = DecisionStore()
    health = NullHealthMonitor()

    class DummyDetector:
        def detect(self, f, road_id=None): return []

    pipeline = VideoPipeline(
        video_paths={1: "uploads/road1.mp4", 2: "uploads/road2.mp4"},
        clock=clock,
        decision_store=store,
        health_monitor=health,
        detector=DummyDetector(),
        roads_yaml="configs/roads.yaml"
    )

    # 1. Start pipeline
    pipeline.start()
    assert pipeline.is_running is True
    assert len(pipeline._decoder_threads) == 2
    assert pipeline._inference_thread.is_alive()

    # 2. Stop pipeline
    pipeline.stop()
    assert pipeline.is_running is False
    for t in pipeline._decoder_threads:
        assert not t.is_alive()

    # 3. Simulate putting stale items into buffers and active emergencies
    pipeline._active_emergency_events[(1, 99)] = MagicMock()
    pipeline.frame_buffers[1].push(None, 0.0, 1)

    # 4. Restart pipeline
    pipeline.start()
    assert pipeline.is_running is True
    # Stale active emergencies must have been cleared
    assert len(pipeline._active_emergency_events) == 0
    # Frame buffer was flushed
    assert pipeline.frame_buffers[1].depth == 0

    pipeline.stop()


# ---------------------------------------------------------------------------
# 8. EmergencyTracker Class Consistency
# ---------------------------------------------------------------------------
def test_emergency_tracker_class_consistency():
    tracker = EmergencyTracker(road_id=4)

    # Step 1: Detect Ambulance with high confidence (0.88)
    amb_det = Detection(
        bbox=[100.0, 100.0, 50.0, 50.0],
        category_id=100,
        score=0.88,
        source="emergency_v1",
        emergency=True
    )
    events = []
    for i in range(3):
        events.extend(tracker.update([amb_det], timestamp=float(i)))

    approaching = [e for e in events if e.state == "APPROACHING"]
    assert len(approaching) >= 1
    assert approaching[0].category_id == 100
    assert approaching[0].confidence == pytest.approx(0.88)

    # Step 2: Now feed a noisy lower-confidence Fire Engine detection (0.45) at same bbox
    fire_det = Detection(
        bbox=[102.0, 101.0, 50.0, 50.0],
        category_id=101,
        score=0.45,
        source="emergency_v1",
        emergency=True
    )
    tracker.update([fire_det], timestamp=3.0)

    # Track must retain category_id=100 (Ambulance), NOT be corrupted to 101
    track = list(tracker._tracks.values())[0]
    assert track.category_id == 100, "Track category must remain Ambulance despite lower-confidence noisy match"


# ---------------------------------------------------------------------------
# 9. API Emergency Event Serialization
# ---------------------------------------------------------------------------
def test_api_emergency_event_serialization():
    clock = SimulationClock(100.0)
    health = NullHealthMonitor()
    store = DecisionStore()
    sig = SignalStateMachine(initial_road=1)
    inject_dependencies(clock, health, store, sig, pipeline=None)

    e_amb = EmergencyEvent(
        event_id=1,
        track_id=10,
        category_id=100,
        road_id=RoadId.ROAD_4,
        state="APPROACHING",
        bbox=[0.0, 0.0, 10.0, 10.0],
        confidence=0.88,
        timestamp=100.0
    )
    e_fire = EmergencyEvent(
        event_id=2,
        track_id=20,
        category_id=101,
        road_id=RoadId.ROAD_2,
        state="CROSSED",
        bbox=[0.0, 0.0, 10.0, 10.0],
        confidence=0.60,
        timestamp=90.0
    )

    decision = TrafficDecision(
        timestamp=100.0,
        road_states=[],
        active_emergencies=[e_fire, e_amb],  # e_fire inserted first
        selected_road=RoadId.ROAD_4,
        recommended_green_duration=15.0,
        decision_reason="EMERGENCY_PREEMPTION",
        system_mode="EMERGENCY"
    )
    store.publish(decision)

    state = build_dashboard_state()
    emergencies = state["emergencies"]
    assert len(emergencies) == 2
    # Primary emergency (APPROACHING, highest confidence) MUST be emergencies[0]
    assert emergencies[0]["type"] == "ambulance"
    assert emergencies[0]["confidence"] == 0.88
    assert emergencies[0]["road_id"] == 4
    assert emergencies[0]["state"] == "APPROACHING"

    assert emergencies[1]["type"] == "fire_engine"
    assert emergencies[1]["state"] == "CROSSED"


# ---------------------------------------------------------------------------
# 10. Dashboard Emergency Label Consistency
# ---------------------------------------------------------------------------
def test_dashboard_emergency_label_consistency():
    clock = SimulationClock(100.0)
    health = NullHealthMonitor()
    store = DecisionStore()
    sig = SignalStateMachine(initial_road=1)
    inject_dependencies(clock, health, store, sig, pipeline=None)

    e_amb = EmergencyEvent(
        event_id=1,
        track_id=10,
        category_id=100,
        road_id=RoadId.ROAD_4,
        state="APPROACHING",
        bbox=[0.0, 0.0, 10.0, 10.0],
        confidence=0.88,
        timestamp=100.0
    )

    decision = TrafficDecision(
        timestamp=100.0,
        road_states=[],
        active_emergencies=[e_amb],
        selected_road=RoadId.ROAD_4,
        recommended_green_duration=15.0,
        decision_reason="EMERGENCY_PREEMPTION",
        system_mode="EMERGENCY"
    )
    store.publish(decision)

    state = build_dashboard_state()
    # Explanation in decision must state AMBULANCE
    assert "AMBULANCE" in state["decision"]["explanation"]
    # Primary emergency must state ambulance
    assert state["emergencies"][0]["type"] == "ambulance"


# ---------------------------------------------------------------------------
# 11. Emergency Preemption Sequence
# ---------------------------------------------------------------------------
def test_emergency_preemption_sequence():
    """Verify: emergency preemption → GREEN(road1) → YELLOW → ALL_RED → GREEN(road4)."""
    manager = EmergencyManager()
    fsm = SignalStateMachine(
        green_min_sec=15.0,
        green_max_sec=15.0,
        emergency_max_sec=30.0,
        yellow_sec=3.0,
        all_red_sec=2.0,
        initial_road=1
    )
    now = 0.0
    # Initial tick — FSM starts in GREEN on road 1
    fsm.tick(now, "NORMAL")
    assert fsm.state == GREEN
    assert fsm.active_road == 1

    # Emergency detected on Road 4
    event = EmergencyEvent(
        event_id=1,
        track_id=1,
        category_id=100,
        road_id=RoadId.ROAD_4,
        state="APPROACHING",
        bbox=[0.0, 0.0, 10.0, 10.0],
        confidence=0.85,
        timestamp=now
    )
    chosen_road, reason = manager.resolve_signal_decision(1, [event])
    assert chosen_road == 4
    assert reason == "EMERGENCY_PREEMPTION"

    # Preemption: request_transition sets _emergency_preemption=True (bypasses green_min_sec).
    # Then tick() sees emergency_preemption flag and enters YELLOW immediately.
    fsm.request_transition(target_road=4, now=now, reason="EMERGENCY_PREEMPTION")
    assert fsm._transition_requested is True
    assert fsm._emergency_preemption is True
    fsm.tick(now, "NORMAL")  # Should enter YELLOW immediately (emergency bypasses min)
    assert fsm.state == YELLOW

    # Advance through YELLOW (yellow_sec=3.0s)
    now += 3.1
    fsm.tick(now, "NORMAL")
    assert fsm.state == ALL_RED_CLEARANCE

    # Advance through ALL_RED_CLEARANCE (all_red_sec=2.0s)
    now += 2.1
    fsm.tick(now, "NORMAL")
    assert fsm.state == GREEN
    assert fsm.active_road == 4
    # Emergency preemption → correct road 4 gets GREEN (primary assertion)
    # Note: _emergency_preemption is reset in _enter(YELLOW), so _current_phase_is_emergency
    # is False in the new GREEN phase per FSM design — road assignment is the key invariant.
    assert fsm._transition_requested is False  # Consumed after transition
    assert fsm._emergency_preemption is False  # Cleared during YELLOW phase


# ---------------------------------------------------------------------------
# 12. Emergency Recovery
# ---------------------------------------------------------------------------
def test_emergency_recovery():
    """Verify: after emergency clears, FSM returns to normal adaptive control."""
    manager = EmergencyManager()
    fsm = SignalStateMachine(
        green_min_sec=15.0,
        green_max_sec=15.0,
        emergency_max_sec=30.0,
        yellow_sec=3.0,
        all_red_sec=2.0,
        initial_road=4
    )
    now = 0.0
    # Initial tick; mark phase as emergency
    fsm.tick(now, "NORMAL")
    fsm._current_phase_is_emergency = True  # Simulate we're in an emergency GREEN phase

    # Emergency clears -> active_emergencies is now empty
    chosen_road, reason = manager.resolve_signal_decision(2, [])
    assert chosen_road == 2
    assert reason == "NORMAL_PRIORITY"

    # Advance past green_min_sec (15.0s) so transition is allowed
    now += 15.5
    # Request normal transition to road 2 (no emergency flag)
    accepted = fsm.request_transition(target_road=2, now=now, reason="NORMAL_PRIORITY")
    assert accepted is True
    # Drive FSM forward — should enter YELLOW
    fsm.tick(now, "NORMAL")
    assert fsm.state == YELLOW

    # Advance through YELLOW clearance (yellow_sec=3.0s)
    now += 3.1
    fsm.tick(now, "NORMAL")
    assert fsm.state == ALL_RED_CLEARANCE

    # Advance through ALL_RED_CLEARANCE (all_red_sec=2.0s)
    now += 2.1
    fsm.tick(now, "NORMAL")
    assert fsm.state == GREEN
    assert fsm.active_road == 2
    # After a non-emergency transition, emergency preemption flag is cleared
    assert fsm._emergency_preemption is False
    assert fsm._transition_requested is False

