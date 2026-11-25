"""
tests/test_integration_phase3_to_phase4.py
==========================================
Integration test to verify Phase 3 (RoadMetrics) output directly pipes into
Phase 4 (road_load rank_roads) without breaks.
"""

from schemas.contracts import Track, RoadId
from tracking.road_metrics import RoadMetrics
from decision.road_load import RoadLoadEngine

def test_phase3_to_phase4_integration():
    # Setup Phase 3
    stop_lines = {
        RoadId.ROAD_1: [(0, 100), (100, 100)],
        RoadId.ROAD_2: [(0, 100), (100, 100)],
        RoadId.ROAD_3: [(0, 100), (100, 100)],
        RoadId.ROAD_4: [(0, 100), (100, 100)]
    }
    metrics = RoadMetrics(stop_lines=stop_lines, stop_line_distance=50.0, stopped_velocity_threshold=1.0)
    
    # Create some traffic
    # Road 1: 1 Bus stopped (high pce, high queue, wait=0)
    t1 = Track(track_id=1, bbox=[10,80,10,10], category_id=5, score=0.9, velocity=(0.0, 0.0), road_id=RoadId.ROAD_1)
    
    # Road 2: 1 Hatchback stopped (lower pce, lower queue, wait=0)
    t2 = Track(track_id=2, bbox=[10,80,10,10], category_id=1, score=0.9, velocity=(0.0, 0.0), road_id=RoadId.ROAD_2)
    
    # Road 3: Moving traffic only (no queue)
    t3 = Track(track_id=3, bbox=[10,80,10,10], category_id=1, score=0.9, velocity=(5.0, 0.0), road_id=RoadId.ROAD_3)
    
    # Run Phase 3
    states = metrics.build_road_state([t1, t2, t3], 0.0)
    
    # Ensure all 4 roads exist in state output
    assert len(states) == 4
    
    # Pipe directly to Phase 4
    engine = RoadLoadEngine()
    ranked_states = engine.rank_roads(states)
    
    # 3. Verification
    # Ensure queue_length is a genuine int count
    assert isinstance(ranked_states[0].queue_length, int), "queue_length must be an integer count, not a float"
    
    # Check that it matches the hand-counted stopped vehicles
    # Road 1 has 1 stopped bus, so count should be 1
    state_r1 = next(s for s in ranked_states if s.road_id == RoadId.ROAD_1)
    assert state_r1.queue_length == 1
    
    # Road 1 should be ranked highest (most congestion/queue/pce)
    assert ranked_states[0].road_id == RoadId.ROAD_1
    
    # Road 2 should be second (some queue/pce)
    assert ranked_states[1].road_id == RoadId.ROAD_2
    
    # We successfully piped from Phase 3 to Phase 4 end-to-end
