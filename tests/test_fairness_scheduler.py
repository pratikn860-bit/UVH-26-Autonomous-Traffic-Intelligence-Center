import pytest
from schemas.contracts import RoadState, RoadId
from decision.fairness_scheduler import FairnessScheduler

def create_mock_state(road_id: RoadId) -> RoadState:
    return RoadState(
        road_id=road_id,
        count=1,
        pce_load=1.0,
        density=0.1,
        queue_length=1,
        avg_waiting_time=1.0,
        velocity_avg=1.0,
        congestion_level=0.1
    )

def test_hard_consecutive_cap():
    scheduler = FairnessScheduler(max_consecutive_priority=2)
    
    # We create ranked states: Road 1 > Road 2 > Road 3 > Road 4
    states = [
        create_mock_state(RoadId.ROAD_1),
        create_mock_state(RoadId.ROAD_2),
        create_mock_state(RoadId.ROAD_3),
        create_mock_state(RoadId.ROAD_4)
    ]
    
    # First cycle: ROAD_1 selected
    selected = scheduler.select_next_road(states, current_green=None)
    assert selected == RoadId.ROAD_1
    scheduler.update_priority_counters(states, selected, 10.0)
    
    # Second cycle: ROAD_1 is current_green, hasn't exceeded cap yet
    selected = scheduler.select_next_road(states, current_green=RoadId.ROAD_1)
    assert selected == RoadId.ROAD_1
    scheduler.update_priority_counters(states, selected, 20.0)
    
    # Third cycle: ROAD_1 has count 2, hitting the max cap of 2.
    # It should be skipped, selecting ROAD_2.
    selected = scheduler.select_next_road(states, current_green=RoadId.ROAD_1)
    assert selected == RoadId.ROAD_2
    scheduler.update_priority_counters(states, selected, 30.0)
    
    # Fourth cycle: ROAD_2 is now current_green, ROAD_1 counter was reset, so ROAD_1 can be selected again.
    selected = scheduler.select_next_road(states, current_green=RoadId.ROAD_2)
    assert selected == RoadId.ROAD_1

def test_object_mutation():
    scheduler = FairnessScheduler(max_consecutive_priority=2)
    
    states = [
        create_mock_state(RoadId.ROAD_1),
        create_mock_state(RoadId.ROAD_2)
    ]
    
    # Pre-check ids and default values
    id_road_1 = id(states[0])
    id_road_2 = id(states[1])
    assert states[0].consecutive_priority_count == 0
    
    selected = scheduler.select_next_road(states, current_green=RoadId.ROAD_1)
    scheduler.update_priority_counters(states, selected, 123.45)
    
    # Post-check: the exact objects must have been mutated
    assert id(states[0]) == id_road_1
    assert id(states[1]) == id_road_2
    
    assert states[0].consecutive_priority_count == 1
    assert states[0].last_served_timestamp == 123.45
    
    assert states[1].consecutive_priority_count == 0
    assert states[1].last_served_timestamp == 0.0

def test_scheduler_instance_isolation():
    scheduler_a = FairnessScheduler(max_consecutive_priority=2)
    scheduler_b = FairnessScheduler(max_consecutive_priority=2)
    
    states = [create_mock_state(RoadId.ROAD_1)]
    
    # scheduler_a selects Road 1 twice
    scheduler_a.update_priority_counters(states, RoadId.ROAD_1, 10.0)
    scheduler_a.update_priority_counters(states, RoadId.ROAD_1, 20.0)
    
    # Verify scheduler_b still starts with 0
    assert scheduler_a.consecutive_counts[RoadId.ROAD_1] == 2
    assert scheduler_b.consecutive_counts[RoadId.ROAD_1] == 0
    assert scheduler_a.last_served[RoadId.ROAD_1] == 20.0
    assert scheduler_b.last_served[RoadId.ROAD_1] == 0.0
    
    # Verify RoadState stamping is isolated
    states_b = [create_mock_state(RoadId.ROAD_1)]
    scheduler_b.select_next_road(states_b, current_green=None)
    assert states_b[0].consecutive_priority_count == 0

def test_end_to_end_consecutive_cap():
    # Simulate the exact pipeline behavior where Phase 3 yields fresh objects every cycle
    from tracking.road_metrics import RoadMetrics
    from schemas.contracts import Track
    from decision.road_load import RoadLoadEngine
    
    scheduler = FairnessScheduler(max_consecutive_priority=2)
    # Stop lines configuration is optional if we just want dummy tracks with 0 velocity
    metrics_engine = RoadMetrics()
    load_engine = RoadLoadEngine()
    
    # We'll create tracks such that ROAD_1 always has highest load (2 tracks vs 1 track)
    def run_cycle(current_green, current_time):
        tracks = [
            Track(track_id=1, road_id=RoadId.ROAD_1, category_id=1, bbox=(0,0,10,10), velocity=(0,0), score=1.0),
            Track(track_id=2, road_id=RoadId.ROAD_1, category_id=1, bbox=(0,0,10,10), velocity=(0,0), score=1.0),
            Track(track_id=3, road_id=RoadId.ROAD_2, category_id=1, bbox=(0,0,10,10), velocity=(0,0), score=1.0)
        ]
        # Phase 3
        states = metrics_engine.build_road_state(tracks, current_time)
        
        # Verify Phase 3 indeed yields defaults (proving the test is valid)
        for s in states:
            assert s.consecutive_priority_count == 0
            
        # Phase 4
        ranked = load_engine.rank_roads(states)
        assert ranked[0].road_id == RoadId.ROAD_1
        
        # Phase 5
        selected = scheduler.select_next_road(ranked, current_green)
        
        # Verify Phase 5 stamped the objects correctly before returning
        road_1_state = next(s for s in ranked if s.road_id == RoadId.ROAD_1)
        assert road_1_state.consecutive_priority_count == scheduler.consecutive_counts[RoadId.ROAD_1]
        
        scheduler.update_priority_counters(ranked, selected, current_time)
        return selected
        
    # Cycle 1
    winner1 = run_cycle(current_green=None, current_time=1.0)
    assert winner1 == RoadId.ROAD_1
    
    # Cycle 2
    winner2 = run_cycle(current_green=RoadId.ROAD_1, current_time=2.0)
    assert winner2 == RoadId.ROAD_1
    
    # Cycle 3 (ROAD_1 is ranked first but hits cap. current_green is None simulating a signal transition.
    # It must STILL be correctly ineligible due to the cap, not bypassing it just because it lost current_green.
    winner3 = run_cycle(current_green=None, current_time=3.0)
    assert winner3 == RoadId.ROAD_2 # R2 is picked. This legitimately resets R1 to 0 via switch-away rule.
    
    # Cycle 4 (R1's count was legitimately reset by the switch-away rule in cycle 3, so it is eligible again)
    winner4 = run_cycle(current_green=RoadId.ROAD_2, current_time=4.0)
    assert winner4 == RoadId.ROAD_1
    
    # Cycle 5 (R1 is green again and picks up its second consecutive win)
    winner5 = run_cycle(current_green=RoadId.ROAD_1, current_time=5.0)
    assert winner5 == RoadId.ROAD_1

def test_switch_away_reset():
    scheduler = FairnessScheduler(max_consecutive_priority=2)
    states = [create_mock_state(RoadId.ROAD_1), create_mock_state(RoadId.ROAD_3)]
    
    # Road1 -> Road1 -> Road3 -> Road1
    scheduler.update_priority_counters(states, RoadId.ROAD_1, 1.0)
    scheduler.update_priority_counters(states, RoadId.ROAD_1, 2.0)
    assert scheduler.consecutive_counts[RoadId.ROAD_1] == 2
    
    scheduler.update_priority_counters(states, RoadId.ROAD_3, 3.0)
    assert scheduler.consecutive_counts[RoadId.ROAD_1] == 0 # Reset happens here
    
    scheduler.update_priority_counters(states, RoadId.ROAD_1, 4.0)
    assert scheduler.consecutive_counts[RoadId.ROAD_1] == 1 # Final pick leaves it at 1, not 3

def test_all_roads_at_cap_resets_and_warns(caplog):
    import logging
    caplog.set_level(logging.WARNING)
    
    scheduler = FairnessScheduler(max_consecutive_priority=2)
    
    # We create ranked states: Road 1 > Road 2 > Road 3 > Road 4
    states = [
        create_mock_state(RoadId.ROAD_1),
        create_mock_state(RoadId.ROAD_2),
        create_mock_state(RoadId.ROAD_3),
        create_mock_state(RoadId.ROAD_4)
    ]
    
    # Force all to cap in scheduler
    for r in [RoadId.ROAD_1, RoadId.ROAD_2, RoadId.ROAD_3, RoadId.ROAD_4]:
        scheduler.consecutive_counts[r] = 2
        
    selected = scheduler.select_next_road(states, current_green=None)
    
    # Should pick top-ranked road again
    assert selected == RoadId.ROAD_1
    
    # Assert all counters were reset to 0 in internal store
    for r in [RoadId.ROAD_1, RoadId.ROAD_2, RoadId.ROAD_3, RoadId.ROAD_4]:
        assert scheduler.consecutive_counts[r] == 0
        
    # Assert objects were stamped with 0
    for s in states:
        assert s.consecutive_priority_count == 0
        
    assert "ALL-ROADS-AT-CAP reached" in caplog.text

def test_current_green_cannot_bypass_cap():
    scheduler = FairnessScheduler(max_consecutive_priority=2)
    scheduler.consecutive_counts[RoadId.ROAD_1] = 2 # at cap
    
    states = [
        create_mock_state(RoadId.ROAD_1),
        create_mock_state(RoadId.ROAD_2)
    ]
    
    # current_green = None
    selected_1 = scheduler.select_next_road(states, current_green=None)
    assert selected_1 == RoadId.ROAD_2 # Road 1 is rejected
    
    # current_green = RoadId.ROAD_1
    selected_2 = scheduler.select_next_road(states, current_green=RoadId.ROAD_1)
    assert selected_2 == RoadId.ROAD_2 # Road 1 is still rejected
