"""
tests/test_video_pipeline_worker_failures.py
============================================
Phase 8 test: Proves that worker exceptions are caught and reported to HealthMonitor,
and the pipeline doesn't silently die without visibility.
"""

import time
import pytest
from control.video_pipeline import VideoPipeline

from control.clock import SimulationClock
from control.decision_store import DecisionStore
from system_health.health_monitor import NullHealthMonitor

def test_inference_worker_exception_propagates():
    clock = SimulationClock(0.0)
    store = DecisionStore()
    health = NullHealthMonitor()
    
    class ThrowingDetector:
        def detect(self, frame): return []
        
    pipeline = VideoPipeline(
        video_paths={1: "fake"},
        clock=clock,
        decision_store=store,
        health_monitor=health,
        detector=ThrowingDetector(),
        roads_yaml="configs/roads.yaml"
    )
    
    def mock_process_detections(*args, **kwargs):
        raise RuntimeError("Synthetic inference crash")
    pipeline.process_workers[1].process_detections = mock_process_detections
    
    # We must push a frame so inference actually runs and crashes
    pipeline.frame_buffers[1].push(None, 0.1, 1)
    
    # We call the loop directly to ensure it throws and handles it, 
    # instead of starting the thread which we'd have to wait for.
    pipeline.is_running = True
    
    # Run the loop. It should catch the error and set self._exception.
    # It loops `while self.is_running`. But it crashes, so it exits.
    pipeline._inference_loop()
    
    assert "InferenceWorker" in pipeline._exceptions
    assert str(pipeline._exceptions["InferenceWorker"]) == "Synthetic inference crash"
    
    # Verify health monitor received the report
    assert hasattr(health, "_worker_failures")
    failures = health._worker_failures
    assert len(failures) == 1
    assert failures[0][1] == "InferenceWorker"
    assert "Synthetic inference crash" in failures[0][2]

def test_decoder_worker_exception_propagates(monkeypatch):
    clock = SimulationClock(0.0)
    store = DecisionStore()
    health = NullHealthMonitor()
    
    class ThrowingDetector:
        def detect(self, frame): return []
    detector = ThrowingDetector()
    
    import cv2
    def mock_videocapture(*args):
        raise ValueError("Corrupted video file")
        
    monkeypatch.setattr(cv2, "VideoCapture", mock_videocapture)
    
    pipeline = VideoPipeline(
        video_paths={1: "fake"},
        clock=clock,
        decision_store=store,
        health_monitor=health,
        detector=detector,
        roads_yaml="configs/roads.yaml"
    )
    
    pipeline.is_running = True
    pipeline._decoder_loop(1, "fake")
    
    assert "DecoderWorker_1" in pipeline._exceptions
    assert str(pipeline._exceptions["DecoderWorker_1"]) == "Corrupted video file"
    
    assert hasattr(health, "_worker_failures")
    failures = health._worker_failures
    assert len(failures) == 1
    assert failures[0][1] == "DecoderWorker"
    assert "Corrupted video file" in failures[0][2]
