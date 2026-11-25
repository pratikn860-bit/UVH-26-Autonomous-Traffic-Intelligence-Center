import pytest
from schemas.contracts import RoadId, EmergencyEvent
from decision.emergency_manager import EmergencyManager
from configs.constants import MIN_EMERGENCY_CONFIDENCE

from schemas.contracts import RoadId, EmergencyEvent, EmergencyState

def create_event(event_id: int, road_id: RoadId, state: EmergencyState, confidence: float) -> EmergencyEvent:
    return EmergencyEvent(
        event_id=event_id,
        track_id=event_id * 10,
        category_id=100,
        road_id=road_id,
        state=state,
        bbox=[0,0,10,10],
        confidence=confidence
    )

def test_no_emergencies_returns_fairness_pick():
    manager = EmergencyManager()
    pick, reason = manager.resolve_signal_decision(RoadId.ROAD_1, [])
    assert pick == RoadId.ROAD_1
    assert reason == "NORMAL_PRIORITY"

def test_high_confidence_override():
    manager = EmergencyManager()
    events = [
        create_event(1, RoadId.ROAD_2, "APPROACHING", MIN_EMERGENCY_CONFIDENCE + 0.1)
    ]
    pick, reason = manager.resolve_signal_decision(RoadId.ROAD_1, events)
    assert pick == RoadId.ROAD_2
    assert reason == "EMERGENCY_PREEMPTION"

def test_low_confidence_ignored():
    manager = EmergencyManager()
    events = [
        create_event(1, RoadId.ROAD_2, "APPROACHING", MIN_EMERGENCY_CONFIDENCE - 0.1)
    ]
    pick, reason = manager.resolve_signal_decision(RoadId.ROAD_1, events)
    assert pick == RoadId.ROAD_1
    assert reason == "NORMAL_PRIORITY"

def test_simultaneous_emergencies_deterministic_resolution():
    manager = EmergencyManager()
    # High confidence on ROAD_3, slightly lower on ROAD_2
    event_high = create_event(1, RoadId.ROAD_3, "APPROACHING", 0.9)
    event_low = create_event(2, RoadId.ROAD_2, "APPROACHING", 0.8)
    
    # Run 20 times to ensure determinism regardless of input order
    for _ in range(20):
        # Order 1
        pick1, reason1 = manager.resolve_signal_decision(RoadId.ROAD_1, [event_high, event_low])
        assert pick1 == RoadId.ROAD_3
        assert reason1 == "EMERGENCY_PREEMPTION"
        
        # Order 2
        pick2, reason2 = manager.resolve_signal_decision(RoadId.ROAD_1, [event_low, event_high])
        assert pick2 == RoadId.ROAD_3
        assert reason2 == "EMERGENCY_PREEMPTION"
        
    # Test tie-breaking by event_id (deterministic fallback)
    event_tie_1 = create_event(3, RoadId.ROAD_2, "APPROACHING", 0.9)
    event_tie_2 = create_event(4, RoadId.ROAD_3, "APPROACHING", 0.9) # Older event has lower ID
    
    # Lower event ID (older event) wins
    pick3, reason3 = manager.resolve_signal_decision(RoadId.ROAD_1, [event_tie_1, event_tie_2])
    assert pick3 == RoadId.ROAD_2
    
    pick4, reason4 = manager.resolve_signal_decision(RoadId.ROAD_1, [event_tie_2, event_tie_1])
    assert pick4 == RoadId.ROAD_2

def test_cleared_event_raises_assertion():
    manager = EmergencyManager()
    events = [
        create_event(1, RoadId.ROAD_2, "CLEARED", 0.9)
    ]
    with pytest.raises(ValueError, match="CLEARED events must be excluded"):
        manager.resolve_signal_decision(RoadId.ROAD_1, events)

def test_fairness_counters_not_incremented_on_emergency():
    """Integration test combining Phase 5 + Phase 6 logic."""
    from decision.fairness_scheduler import FairnessScheduler
    from schemas.contracts import RoadState
    
    scheduler = FairnessScheduler(max_consecutive_priority=2)
    manager = EmergencyManager()
    
    # Setup initial mock states
    def make_state(rid): return RoadState(road_id=rid, count=0, pce_load=0, density=0, queue_length=0, avg_waiting_time=0, velocity_avg=0, congestion_level=0)
    states = [make_state(RoadId.ROAD_1), make_state(RoadId.ROAD_2)]
    
    # CYCLE 1: Normal priority for Road 1
    fairness_pick = scheduler.select_next_road(states, current_green=None)
    pick, reason = manager.resolve_signal_decision(fairness_pick, [])
    assert pick == RoadId.ROAD_1
    assert reason == "NORMAL_PRIORITY"
    
    # Update logic (main loop call site behavior): only update on normal priority
    if reason == "NORMAL_PRIORITY":
        scheduler.update_priority_counters(states, pick, 1.0)
        
    assert scheduler.consecutive_counts[RoadId.ROAD_1] == 1
    
    # CYCLE 2: Emergency on Road 2!
    fairness_pick_2 = scheduler.select_next_road(states, current_green=RoadId.ROAD_1)
    events = [create_event(2, RoadId.ROAD_2, "APPROACHING", 0.9)]
    pick2, reason2 = manager.resolve_signal_decision(fairness_pick_2, events)
    
    assert pick2 == RoadId.ROAD_2
    assert reason2 == "EMERGENCY_PREEMPTION"
    
    # Simulated main loop logic: do NOT call update_priority_counters on emergency
    if reason2 == "NORMAL_PRIORITY":
        scheduler.update_priority_counters(states, pick2, 2.0)
        
    # Prove that the fairness counters are entirely untouched
    assert scheduler.consecutive_counts[RoadId.ROAD_1] == 1
    assert scheduler.consecutive_counts[RoadId.ROAD_2] == 0
