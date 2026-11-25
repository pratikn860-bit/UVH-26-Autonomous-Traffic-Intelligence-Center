"""
tests/test_dynamic_pipeline_scheduler.py
=========================================
Unit tests for Task 3 Phase 3: Dynamic Pipeline Scheduling & Buffer Optimization.
Covers:
1. Fresh-frame retrieval via pop_latest() and stale-frame dropping.
2. Buffer flush and memory reference clearing.
3. Fair round-robin road selection under balanced load.
4. Emergency candidate interleaved priority scheduling.
5. Max consecutive priority cap enforcement.
6. Starvation deadline override.
7. Clean state reset across STOP and START lifecycle cycles.
"""

import time
import pytest
from control.video_pipeline import LatestFrameBuffer, VideoPipeline
from control.clock import SimulationClock
from control.decision_store import DecisionStore
from system_health.health_monitor import NullHealthMonitor


class DummyDetector:
    def detect(self, frame, road_id=None):
        return []


def test_buffer_pop_latest_drops_stale_frames():
    """Verify pop_latest() retrieves newest frame and purges stale intermediate frames."""
    buf = LatestFrameBuffer(capacity=5)
    
    buf.push("f1", 1.0, 1)
    buf.push("f2", 2.0, 2)
    buf.push("f3", 3.0, 3)
    
    assert buf.depth == 3
    assert buf.frames_dropped == 0
    
    # pop_latest should return f3 and drop f1 and f2
    item = buf.pop_latest()
    assert item is not None
    assert item["frame"] == "f3"
    assert item["frame_idx"] == 3
    assert buf.frames_dropped == 2
    assert buf.depth == 0


def test_buffer_flush_clears_memory_and_queue():
    """Verify flush() clears all frames and purges memory references."""
    buf = LatestFrameBuffer(capacity=3)
    buf.push({"image": "pixel_data"}, 1.0, 1)
    buf.push({"image": "pixel_data_2"}, 2.0, 2)
    assert buf.depth == 2
    
    buf.flush()
    assert buf.depth == 0
    assert buf.pop(block=False) is None


@pytest.fixture
def mock_pipeline():
    clock = SimulationClock(0.0)
    store = DecisionStore()
    health = NullHealthMonitor()
    detector = DummyDetector()
    pipeline = VideoPipeline(
        video_paths={1: "dummy1", 2: "dummy2", 3: "dummy3", 4: "dummy4"},
        clock=clock,
        decision_store=store,
        health_monitor=health,
        detector=detector,
        roads_yaml="configs/roads.yaml"
    )
    return pipeline


def test_scheduler_fair_round_robin_selection(mock_pipeline):
    """Verify fair round-robin scheduling across all 4 roads when all have frames."""
    pipe = mock_pipeline
    
    # Push 1 frame to all 4 road buffers
    for r in [1, 2, 3, 4]:
        pipe.frame_buffers[r].push(f"frame_{r}", 1.0, 1)

    t_now = 100.0
    selections = []
    for _ in range(8):
        chosen = pipe._select_next_road(t_now)
        assert chosen is not None
        selections.append(chosen)
        t_now += 0.05
        # Re-push so buffer remains non-empty
        pipe.frame_buffers[chosen].push(f"frame_{chosen}", t_now, 2)

    # Every road should be selected exactly twice in 8 steps
    for r in [1, 2, 3, 4]:
        assert selections.count(r) == 2


def test_scheduler_emergency_candidate_priority_and_cap(mock_pipeline):
    """Verify emergency candidate receives interleaved priority capped at max_consecutive."""
    pipe = mock_pipeline
    pipe._road_scheduler_max_consecutive = 2
    
    # All roads have frames
    for r in [1, 2, 3, 4]:
        pipe.frame_buffers[r].push(f"frame_{r}", 1.0, 1)

    # Mark Road 4 as an active emergency candidate
    pipe._active_emergency_candidate_roads.add(4)

    t_now = 100.0
    selections = []
    for _ in range(10):
        chosen = pipe._select_next_road(t_now)
        selections.append(chosen)
        t_now += 0.05
        pipe.frame_buffers[chosen].push(f"frame_{chosen}", t_now, 2)

    # Road 4 should receive elevated selection frequency
    assert selections.count(4) >= 4
    
    # Road 4 must NEVER be selected 3 consecutive times (cap is 2)
    for i in range(len(selections) - 2):
        assert not (selections[i] == 4 and selections[i+1] == 4 and selections[i+2] == 4)


def test_scheduler_starvation_prevention(mock_pipeline):
    """Verify starvation deadline (> 0.65s) forces selection of unserved roads."""
    pipe = mock_pipeline
    
    for r in [1, 2, 3, 4]:
        pipe.frame_buffers[r].push(f"frame_{r}", 1.0, 1)

    # Simulate Road 2 hasn't been served for 0.8s
    t_now = 100.0
    pipe._road_scheduler_last_time[1] = 99.8
    pipe._road_scheduler_last_time[2] = 99.1  # Starved: 100.0 - 99.1 = 0.9s > 0.65s
    pipe._road_scheduler_last_time[3] = 99.7
    pipe._road_scheduler_last_time[4] = 99.9

    # Even if Road 4 is an emergency candidate, Road 2 MUST be selected due to starvation deadline
    pipe._active_emergency_candidate_roads.add(4)
    chosen = pipe._select_next_road(t_now)
    assert chosen == 2


def test_pipeline_restart_cleans_scheduler_state(mock_pipeline):
    """Verify STOP and START cycle completely resets scheduler state and flushes buffers."""
    pipe = mock_pipeline
    pipe._active_emergency_candidate_roads.add(4)
    pipe._road_scheduler_last_road = 4
    pipe._road_scheduler_consecutive[4] = 2
    pipe.frame_buffers[4].push("stale", 1.0, 1)

    pipe.start()
    assert len(pipe._active_emergency_candidate_roads) == 0
    assert pipe._road_scheduler_last_road is None
    assert pipe._road_scheduler_consecutive[4] == 0
    assert pipe.frame_buffers[4].depth == 0
    pipe.stop()

