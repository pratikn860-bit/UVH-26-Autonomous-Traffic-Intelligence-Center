"""
tests/test_road_load.py
=======================
Test the traffic decision engine ranking logic (Phase 4).
"""

import time
import pytest
from schemas.contracts import RoadState, RoadId
from decision.road_load import RoadLoadEngine


def test_normalize_rolling_window():
    engine = RoadLoadEngine(normalization_window=300)
    
    # 1. Test basic normalization
    assert engine._normalize(10.0, 'metric', 1) == 1.0
    assert engine._normalize(5.0, 'metric', 1) == 0.5
    
    # 2. Test synthetic sequence of 300+ frames to verify max ages out
    # Fill the deque (maxlen=300) with 0.0s, but keep it at 299 elements so the 10.0 is still in
    for _ in range(297):
        engine._normalize(0.0, 'metric', 1)
        
    # At this point, the window has 10.0, 5.0, and 297 zeros (total 299).
    # The max is still 10.0. The next normalize call will be the 300th element.
    assert engine._normalize(2.0, 'metric', 1) == 0.2
    
    # Let's cleanly push 300 elements to flush everything.
    for _ in range(300):
        engine._normalize(1.0, 'metric', 1)
        
    # Now max is 1.0. A value of 0.5 should be 0.5
    assert engine._normalize(0.5, 'metric', 1) == 0.5


def test_compute_road_load_score():
    engine = RoadLoadEngine()
    
    # Weights: pce=0.35, queue=0.25, waiting=0.20, congestion=0.20
    # Ensure normalizers have exactly known maxes:
    engine.normalizers = {
        'pce': {1: [100.0]},
        'queue': {1: [50.0]},
        'waiting': {1: [10.0]}
    }
    # Values: pce=50 (norm=0.5), queue=10 (norm=0.2), waiting=5 (norm=0.5), congestion=0.8
    # Score = (0.35 * 0.5) + (0.25 * 0.2) + (0.20 * 0.5) + (0.20 * 0.8)
    # Score = 0.175 + 0.05 + 0.10 + 0.16 = 0.485
    
    state = RoadState(
        road_id=RoadId.ROAD_1,
        count=10,
        pce_load=50.0,
        density=0.0,
        queue_length=10,
        avg_waiting_time=5.0,
        velocity_avg=0.0,
        congestion_level=0.8
    )
    
    score = engine._compute_road_load_score(state)
    assert pytest.approx(score, 1e-4) == 0.485
    assert state.road_load_score == score


def test_rank_roads_basic_and_tie_breaking():
    engine = RoadLoadEngine()
    engine.normalizers = {
        'pce': {1: [1.0], 2: [1.0], 3: [1.0], 4: [1.0]},
        'queue': {1: [1.0], 2: [1.0], 3: [1.0], 4: [1.0]},
        'waiting': {1: [1.0], 2: [1.0], 3: [1.0], 4: [1.0]}
    }
    
    # Road 1: Score 1.0
    r1 = RoadState(road_id=RoadId.ROAD_1, count=1, pce_load=1.0, density=0.0, queue_length=1, avg_waiting_time=1.0, velocity_avg=0.0, congestion_level=1.0)
    
    # Road 2: wait=1.0 (0.20), queue=0.0, pce=0.5 (0.175), cong=0.625 (0.125) => 0.175 + 0 + 0.20 + 0.125 = 0.5
    r2 = RoadState(road_id=RoadId.ROAD_2, count=1, pce_load=0.5, density=0.0, queue_length=0, avg_waiting_time=1.0, velocity_avg=0.0, congestion_level=0.625)
    
    # Road 3: wait=0.0, queue=1.0 (0.25), pce=0.5 (0.175), cong=0.375 (0.075) => 0.175 + 0.25 + 0 + 0.075 = 0.5
    r3 = RoadState(road_id=RoadId.ROAD_3, count=1, pce_load=0.5, density=0.0, queue_length=1, avg_waiting_time=0.0, velocity_avg=0.0, congestion_level=0.375)
    
    # Road 4: Score 0.0
    r4 = RoadState(road_id=RoadId.ROAD_4, count=0, pce_load=0.0, density=0.0, queue_length=0, avg_waiting_time=0.0, velocity_avg=0.0, congestion_level=0.0)
    
    states = [r4, r2, r3, r1]
    
    ranked = engine.rank_roads(states)
    
    # Expected ranking: r1 (1.0), r2 (0.5, tie-break high wait), r3 (0.5, tie-break low wait), r4 (0.0)
    assert ranked[0].road_id == RoadId.ROAD_1
    assert ranked[1].road_id == RoadId.ROAD_2
    assert ranked[2].road_id == RoadId.ROAD_3
    assert ranked[3].road_id == RoadId.ROAD_4


def test_final_deterministic_tie_break():
    engine = RoadLoadEngine()
    engine.normalizers = {
        'pce': {1: [1.0], 2: [1.0], 3: [1.0], 4: [1.0]},
        'queue': {1: [1.0], 2: [1.0], 3: [1.0], 4: [1.0]},
        'waiting': {1: [1.0], 2: [1.0], 3: [1.0], 4: [1.0]}
    }
    
    r2 = RoadState(road_id=RoadId.ROAD_2, count=1, pce_load=0.5, density=0.0, queue_length=1, avg_waiting_time=0.5, velocity_avg=0.0, congestion_level=0.5)
    r3 = RoadState(road_id=RoadId.ROAD_3, count=1, pce_load=0.5, density=0.0, queue_length=1, avg_waiting_time=0.5, velocity_avg=0.0, congestion_level=0.5)
    
    # Tie broken by road_id descending (ROAD_3 > ROAD_2)
    ranked1 = engine.rank_roads([r2, r3])
    assert ranked1[0].road_id == RoadId.ROAD_3
    assert ranked1[1].road_id == RoadId.ROAD_2
    
    ranked2 = engine.rank_roads([r3, r2])
    assert ranked2[0].road_id == RoadId.ROAD_3
    assert ranked2[1].road_id == RoadId.ROAD_2


def test_cold_start_normalization():
    engine = RoadLoadEngine()
    
    states = [
        RoadState(road_id=RoadId.ROAD_1, count=1, pce_load=10.0, density=0.0, queue_length=0, avg_waiting_time=0.0, velocity_avg=0.0, congestion_level=0.0),
        RoadState(road_id=RoadId.ROAD_2, count=1, pce_load=5.0, density=0.0, queue_length=0, avg_waiting_time=0.0, velocity_avg=0.0, congestion_level=0.0),
        RoadState(road_id=RoadId.ROAD_3, count=1, pce_load=2.0, density=0.0, queue_length=0, avg_waiting_time=0.0, velocity_avg=0.0, congestion_level=0.0),
        RoadState(road_id=RoadId.ROAD_4, count=1, pce_load=0.0, density=0.0, queue_length=0, avg_waiting_time=0.0, velocity_avg=0.0, congestion_level=0.0)
    ]
    
    engine.rank_roads(states)
    
    assert states[0].road_load_score == 0.35 # (pce weight) * 1.0
    assert states[1].road_load_score == 0.35 # (pce weight) * 1.0
    assert states[2].road_load_score == 0.35 # (pce weight) * 1.0
    assert states[3].road_load_score == 0.0


def test_engine_isolation():
    # Prove that two engines do not share state
    engine1 = RoadLoadEngine()
    engine2 = RoadLoadEngine()
    
    r1 = RoadState(road_id=RoadId.ROAD_1, count=1, pce_load=10.0, density=0.0, queue_length=0, avg_waiting_time=0.0, velocity_avg=0.0, congestion_level=0.0)
    engine1.rank_roads([r1])
    
    assert max(engine1.normalizers['pce'][RoadId.ROAD_1.value]) == 10.0
    assert 'pce' not in engine2.normalizers
    
    r1_b = RoadState(road_id=RoadId.ROAD_1, count=1, pce_load=5.0, density=0.0, queue_length=0, avg_waiting_time=0.0, velocity_avg=0.0, congestion_level=0.0)
    engine2.rank_roads([r1_b])
    
    # engine2 should treat 5.0 as its cold start max, so norm = 1.0 -> score = 0.35
    assert pytest.approx(r1_b.road_load_score, 1e-4) == 0.35
    # While engine1 would treat 5.0 as 0.5 -> score = 0.175
    engine1.rank_roads([r1_b])
    assert pytest.approx(r1_b.road_load_score, 1e-4) == 0.175


def test_engine_replay_reset():
    # Prove that we can reset session by just instantiating a new engine
    engine1 = RoadLoadEngine()
    r1 = RoadState(road_id=RoadId.ROAD_1, count=1, pce_load=10.0, density=0.0, queue_length=0, avg_waiting_time=0.0, velocity_avg=0.0, congestion_level=0.0)
    engine1.rank_roads([r1])
    
    # New session
    engine_reset = RoadLoadEngine()
    r1_b = RoadState(road_id=RoadId.ROAD_1, count=1, pce_load=5.0, density=0.0, queue_length=0, avg_waiting_time=0.0, velocity_avg=0.0, congestion_level=0.0)
    engine_reset.rank_roads([r1_b])
    assert pytest.approx(r1_b.road_load_score, 1e-4) == 0.35


def test_rank_roads_performance():
    engine = RoadLoadEngine()
    states = [
        RoadState(road_id=RoadId.ROAD_1, count=1, pce_load=0.5, density=0.0, queue_length=1, avg_waiting_time=0.5, velocity_avg=0.0, congestion_level=0.5),
        RoadState(road_id=RoadId.ROAD_2, count=1, pce_load=0.4, density=0.0, queue_length=1, avg_waiting_time=0.4, velocity_avg=0.0, congestion_level=0.4),
        RoadState(road_id=RoadId.ROAD_3, count=1, pce_load=0.9, density=0.0, queue_length=0, avg_waiting_time=0.9, velocity_avg=0.0, congestion_level=0.1),
        RoadState(road_id=RoadId.ROAD_4, count=0, pce_load=0.0, density=0.0, queue_length=0, avg_waiting_time=0.0, velocity_avg=0.0, congestion_level=0.0)
    ]
    
    # Warmup
    engine.rank_roads(states)
    
    iterations = 1000
    start = time.perf_counter()
    for _ in range(iterations):
        engine.rank_roads(states)
    end = time.perf_counter()
    
    avg_duration_ms = ((end - start) / iterations) * 1000.0
    assert avg_duration_ms < 0.5, f"Performance issue: rank_roads took {avg_duration_ms:.4f}ms"
