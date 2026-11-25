import pytest
import numpy as np
from ultralytics import YOLO
from detection.dual import DualInferenceDetector
from unittest.mock import MagicMock, patch
import torch

class MockBox:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = torch.tensor([xyxy])
        self.conf = torch.tensor([conf])
        self.cls = torch.tensor([cls])

class MockResult:
    def __init__(self, boxes):
        self.boxes = boxes

def test_adaptive_emergency_cadence():
    # Setup mock YOLO models
    with patch('detection.dual.YOLO') as MockYOLO:
        detector = DualInferenceDetector(
            traffic_weights="dummy",
            emergency_weights="dummy",
            traffic_conf=0.25,
            emergency_conf=0.6,
            dup_iou_thresh=0.5
        )
    
    # Mock traffic model to return empty
    detector.traffic_model = MagicMock()
    detector.traffic_model.return_value = [MockResult([])]
    
    # Mock emergency model to track calls
    detector.emergency_model = MagicMock()
    
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    
    # Run 4 frames, emergency model should NOT be called
    for _ in range(4):
        detector.detect(frame)
    
    assert detector.emergency_model.call_count == 0
    
    # Frame 10: emergency model should be called. Let it return a sub-threshold hit.
    # emergency class offset is 100, we mock YOLO returning cls=0 (which becomes 100)
    detector.emergency_model.return_value = [MockResult([
        MockBox(xyxy=[0, 0, 10, 10], conf=0.20, cls=0) # 0.20 is > 0.15, triggers high freq
    ])]
    
    dets = detector.detect(frame)
    assert detector.emergency_model.call_count == 1
    # The 0.20 hit is < 0.6, so it should be filtered out from the final results
    assert len(dets) == 0
    
    # High frequency mode should be active for the next 15 frames
    # Let's run 1 more frame, emergency model should be called again (even though it's frame 11)
    detector.emergency_model.reset_mock()
    detector.emergency_model.return_value = [MockResult([
        MockBox(xyxy=[0, 0, 10, 10], conf=0.70, cls=0) # Peak visibility!
    ])]
    
    dets = detector.detect(frame)
    assert detector.emergency_model.call_count == 1
    assert len(dets) == 1
    assert dets[0]["emergency"] is True
    assert dets[0]["score"] == pytest.approx(0.70)

    # Let's run past the 15 frame high freq window (we are at frame 11, it lasts until 10+15=25)
    # We run frame 12 to 25 with no detections
    detector.emergency_model.reset_mock()
    detector.emergency_model.return_value = [MockResult([])]
    for _ in range(12, 26):
        detector.detect(frame)
        
    assert detector.emergency_model.call_count == 14 # Frames 12-25 (14 frames)
    
    # Frame 26 is no longer < high_freq_until (which is 26).
    # Since 26 % 10 != 0, it should NOT run the emergency model.
    detector.emergency_model.reset_mock()
    detector.detect(frame)
    assert detector.emergency_model.call_count == 0
