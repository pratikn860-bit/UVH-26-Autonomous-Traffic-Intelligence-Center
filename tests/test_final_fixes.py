import os
import sys
import yaml
import pytest
from unittest.mock import MagicMock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "backend-api"))

from configs.constants import MIN_EMERGENCY_CONFIDENCE
from detection.dual import DualInferenceDetector
from schemas.contracts import Detection, EmergencyEvent, RoadState
from decision.emergency_manager import EmergencyManager
from tracking.road_assignment import load_roi_polygons
from control.signal_state_machine import SignalStateMachine
from process_worker import ProcessWorker

def test_1_emergency_model_resolves_to_best_pt():
    with open(os.path.join(ROOT, "configs", "models.yaml")) as f:
        cfg = yaml.safe_load(f)
    weights = cfg['backbones']['dual_inference']['emergency_weights']
    assert weights == "weights/emergency/best.pt"

def test_2_emergency_confidence_accepted():
    assert MIN_EMERGENCY_CONFIDENCE == 0.6
    manager = EmergencyManager()
    e = EmergencyEvent(event_id=1, track_id=1, road_id=4, category_id=100, state="APPROACHING", confidence=0.61, bbox=[0,0,10,10])
    chosen, reason = manager.resolve_signal_decision(1, [e])
    assert chosen == 4
    assert reason == "EMERGENCY_PREEMPTION"

def test_3_road_specific_roi_works():
    roi = load_roi_polygons(os.path.join(ROOT, "configs", "roads.yaml"))
    assert list(roi[1].exterior.coords) == [(0.0, 0.0), (640.0, 0.0), (640.0, 360.0), (0.0, 360.0), (0.0, 0.0)]
    assert list(roi[2].exterior.coords) == [(0.0, 0.0), (3840.0, 0.0), (3840.0, 2160.0), (0.0, 2160.0), (0.0, 0.0)]
    assert list(roi[3].exterior.coords) == [(0.0, 0.0), (360.0, 0.0), (360.0, 640.0), (0.0, 640.0), (0.0, 0.0)]
    assert list(roi[4].exterior.coords) == [(0.0, 0.0), (1920.0, 0.0), (1920.0, 1080.0), (0.0, 1080.0), (0.0, 0.0)]

def test_4_road_4_vehicles_survive_roi():
    worker = ProcessWorker(camera_id="road_4")
    d1 = Detection(bbox=[1000, 500, 100, 100], category_id=2, score=0.9, source="uvh26", emergency=False)
    worker.process_detections([d1])
    worker.process_detections([d1])
    tracks, emg = worker.process_detections([d1]) # 3rd hit
    assert len(tracks) > 0

def test_4b_road_2_vehicles_survive_roi():
    worker = ProcessWorker(camera_id="road_2")
    # Road 2 is 3840x2160, test a point outside all other ROIs
    d1 = Detection(bbox=[3000, 2000, 100, 100], category_id=2, score=0.9, source="uvh26", emergency=False)
    worker.process_detections([d1])
    worker.process_detections([d1])
    tracks, emg = worker.process_detections([d1])
    assert len(tracks) > 0

def test_4c_road_3_vehicles_survive_roi():
    worker = ProcessWorker(camera_id="road_3")
    # Road 3 is 360x640, test a point outside Road 1 (y>360) and within Road 3
    d1 = Detection(bbox=[100, 500, 50, 50], category_id=2, score=0.9, source="uvh26", emergency=False)
    worker.process_detections([d1])
    worker.process_detections([d1])
    tracks, emg = worker.process_detections([d1])
    assert len(tracks) > 0

def test_5_emergency_detection_reaches_manager():
    worker = ProcessWorker(camera_id="road_4")
    d1 = Detection(bbox=[1000, 500, 100, 100], category_id=100, score=0.61, source="emergency_v1", emergency=True)
    all_emg = []
    _, emg1 = worker.process_detections([d1])
    _, emg2 = worker.process_detections([d1])
    _, emg3 = worker.process_detections([d1])
    all_emg.extend(emg1 + emg2 + emg3)
    assert len(all_emg) == 1

def test_6_emergency_priority_selects_road_4():
    manager = EmergencyManager()
    e = EmergencyEvent(event_id=1, track_id=1, road_id=4, category_id=100, state="APPROACHING", confidence=0.61, bbox=[0,0,10,10])
    chosen, reason = manager.resolve_signal_decision(2, [e])
    assert chosen == 4
    assert reason == "EMERGENCY_PREEMPTION"

from schemas.contracts import RoadState
from control.decision_store import TrafficDecision


def test_8_no_emergency_detection_does_not_trigger():
    manager = EmergencyManager()
    chosen, reason = manager.resolve_signal_decision(2, [])
    assert chosen == 2
    assert reason == "NORMAL_PRIORITY"

def test_9_speed_dashboard_label():
    with open(os.path.join(ROOT, "dashboard", "static", "script.js"), encoding="utf-8") as f:
        content = f.read()
    assert "Speed (px/frame):" in content
