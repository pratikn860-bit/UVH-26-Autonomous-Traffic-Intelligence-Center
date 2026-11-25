"""
tests/test_video_pipeline_shutdown.py
=====================================
Phase 8 test: Proves that clean shutdown logic properly releases resources
under normal and abnormal conditions.
"""

import time
import pytest
from control.video_pipeline import VideoPipeline

from control.clock import SimulationClock
from control.decision_store import DecisionStore
from system_health.health_monitor import NullHealthMonitor

class DummyDetector:
    def detect(self, frame): return []

def test_normal_shutdown_and_stop_releases_resources(monkeypatch):
    clock = SimulationClock(0.0)
    store = DecisionStore()
    health = NullHealthMonitor()
    detector = DummyDetector()
    
    import cv2
    class MockCap:
        def __init__(self):
            self.frames = 5
            self.released = False
            
        def isOpened(self): return True
        def get(self, prop): return 30.0
        def read(self):
            if self.frames > 0:
                self.frames -= 1
                return True, None
            return False, None
            
        def release(self):
            self.released = True
            
        def set(self, prop, val):
            # When the pipeline tries to loop, we simulate end of test
            pipeline.is_running = False
            
    mock_cap = MockCap()
    monkeypatch.setattr(cv2, "VideoCapture", lambda p: mock_cap)
    
    pipeline = VideoPipeline(
        video_paths={1: "fake"},
        clock=clock,
        decision_store=store,
        health_monitor=health,
        detector=detector,
        roads_yaml="configs/roads.yaml"
    )
    
    pipeline.start()
    
    # Wait for the decoder to exhaust the 5 frames and exit on its own.
    # The decoder loop calls break and then cap.release().
    time.sleep(0.1)
    
    # Now explicitly stop it
    pipeline.stop()
    
    assert mock_cap.released is True
    assert pipeline.is_running is False
    assert pipeline._decoder_threads[0].is_alive() is False
    assert pipeline._inference_thread.is_alive() is False

def test_corrupt_frame_handled_as_end_of_video(monkeypatch):
    clock = SimulationClock(0.0)
    store = DecisionStore()
    health = NullHealthMonitor()
    detector = DummyDetector()
    
    import cv2
    class MockCapCorrupt:
        def isOpened(self): return True
        def get(self, prop): return 30.0
        def read(self):
            # returns False for ret immediately
            return False, None
            
        def release(self):
            pass

        def release(self):
            pass

        def set(self, prop, val):
            pipeline.is_running = False
            
    monkeypatch.setattr(cv2, "VideoCapture", lambda p: MockCapCorrupt())
    
    pipeline = VideoPipeline(
        video_paths={1: "fake"},
        clock=clock,
        decision_store=store,
        health_monitor=health,
        detector=detector,
        roads_yaml="configs/roads.yaml"
    )
    
    pipeline.is_running = True
    # run synchronously to check behavior
    pipeline._decoder_loop(1, "fake")
    
    # Exited gracefully without exception
    assert pipeline._exceptions.get("DecoderWorker_1") is None
