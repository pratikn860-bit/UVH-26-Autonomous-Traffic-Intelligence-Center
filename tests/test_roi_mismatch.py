import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend-api")))
from process_worker import ProcessWorker
from system_health.health_monitor import HealthMonitor

class MockDetector:
    def detect(self, frame):
        return []

def run_roi_test(camera_id, width, height, expected_mismatch):
    hm = HealthMonitor()
    worker = ProcessWorker(camera_id=camera_id, health_monitor=hm)
    # Shape is (height, width, channels)
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    worker.detect(frame, MockDetector())
    snapshot = hm.get_snapshot()
    if expected_mismatch:
        assert "roi_mismatch" in snapshot.degraded_reasons, f"Expected roi_mismatch for {camera_id} at {width}x{height}"
    else:
        assert "roi_mismatch" not in snapshot.degraded_reasons, f"Did NOT expect roi_mismatch for {camera_id} at {width}x{height}"

def test_road_1_valid():
    run_roi_test("road_1", 640, 360, expected_mismatch=False)

def test_road_1_undersized():
    run_roi_test("road_1", 630, 350, expected_mismatch=True)

def test_road_2_valid():
    run_roi_test("road_2", 3840, 2160, expected_mismatch=False)

def test_road_2_undersized():
    run_roi_test("road_2", 1920, 1080, expected_mismatch=True)

def test_road_3_valid():
    run_roi_test("road_3", 360, 640, expected_mismatch=False)

def test_road_3_undersized():
    run_roi_test("road_3", 350, 630, expected_mismatch=True)

def test_road_4_valid():
    run_roi_test("road_4", 1920, 1080, expected_mismatch=False)

def test_road_4_undersized():
    run_roi_test("road_4", 1280, 720, expected_mismatch=True)
