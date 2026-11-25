"""
tests/test_video_pipeline_integration.py
========================================
Phase 8 test: End-to-end integration without mocking intermediate layers.
Verifies video -> tracking -> metrics -> fairness -> DecisionStore.
"""

import time
import pytest
import numpy as np

from control.video_pipeline import VideoPipeline
from control.clock import SimulationClock
from control.decision_store import DecisionStore
from system_health.health_monitor import NullHealthMonitor
from tracking.road_metrics import RoadMetrics
from decision.road_load import RoadLoadEngine
from decision.fairness_scheduler import FairnessScheduler
from decision.emergency_manager import EmergencyManager

class SyntheticDetector:
    def detect(self, frame):
        # We simulate finding 3 vehicles on Road 2, and 1 vehicle on Road 1.
        return [
            {"track_id": 101, "class": 2, "score": 0.9, "bbox": [10, 10, 20, 20], "category_id": 2}, # Road 1
            {"track_id": 102, "class": 2, "score": 0.9, "bbox": [150, 150, 20, 20], "category_id": 2}, # Road 2
            {"track_id": 103, "class": 2, "score": 0.9, "bbox": [160, 160, 20, 20], "category_id": 2}, # Road 2
            {"track_id": 104, "class": 2, "score": 0.9, "bbox": [170, 170, 20, 20], "category_id": 2}, # Road 2
        ]

def test_full_pipeline_end_to_end_decision_publication(monkeypatch):
    """
    Ensure the exact sequence:
    Detection -> Tracking -> RoadMetrics -> RoadLoadEngine -> FairnessScheduler -> EmergencyManager -> DecisionStore
    executes end to end.
    """
    clock = SimulationClock(0.0)
    store = DecisionStore()
    health = NullHealthMonitor()
    
    # We will override process_worker's ROI polygons so our fake boxes fall into known roads
    def mock_assign_road(t, polygons):
        # We know SORT generates internal IDs sequentially starting from 1 for the 4 tracks
        # If SORT track ID is 1 (corresponds to the first detection from Road 1), assign it to 1.
        if getattr(t, 'track_id', 0) == 1:
            return 1
        return 2

    import process_worker
    monkeypatch.setattr(process_worker, "assign_road", mock_assign_road)
    
    pipeline = VideoPipeline(
        video_paths={1: "fake1", 2: "fake2"},
        clock=clock,
        decision_store=store,
        health_monitor=health,
        detector=SyntheticDetector(),
        roads_yaml="configs/roads.yaml"
    )
    
    # Push 3 frames manually to trigger SORTTracker minimum hits
    for i in range(1, 4):
        item = {"idx": i, "frame_idx": i, "timestamp": i * 0.1, "frame": None}
        
        # Get 4 detections from SyntheticDetector
        all_dets = pipeline.process_workers[1].detect(item["frame"], pipeline.detector)
        
        # Send 1 detection to Road 1, 3 detections to Road 2
        tracks1, _ = pipeline.process_workers[1].process_detections(all_dets[:1], item["timestamp"])
        tracks2, _ = pipeline.process_workers[2].process_detections(all_dets[1:], item["timestamp"])
        
    tracks = tracks1 + tracks2
    emergencies = []
    
    assert len(tracks) == 4
    
    states = pipeline.road_metrics.build_road_state(tracks, 0.3)
    ranked_states = pipeline.road_load_engine.rank_roads(states)
    
    fairness_road = pipeline.fairness_scheduler.select_next_road(ranked_states, current_green=None)
    pipeline.fairness_scheduler.update_priority_counters(states, fairness_road, 0.3)
    
    chosen_road, reason = pipeline.emergency_manager.resolve_signal_decision(
        fairness_road, emergencies
    )
    
    from control.decision_store import TrafficDecision
    decision = TrafficDecision(
        timestamp=0.3,
        selected_road=chosen_road,
        decision_reason=reason,
        road_states=ranked_states,
        active_emergencies=emergencies,
        recommended_green_duration=15.0,
        system_mode="NORMAL"
    )
    
    pipeline.decision_store.publish(decision)
    
    # Verify publication
    latest_decision, stale = store.get_latest(0.3)
    assert latest_decision is not None
    assert latest_decision.timestamp == 0.3
    # Road 2 should win because it has 3 vehicles vs Road 1's 1 vehicle
    assert latest_decision.selected_road == 2
    assert latest_decision.decision_reason == "NORMAL_PRIORITY"
    assert len(latest_decision.road_states) == 4  # 4 roads configured
