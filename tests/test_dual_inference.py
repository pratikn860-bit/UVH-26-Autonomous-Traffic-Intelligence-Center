import unittest
import numpy as np
from unittest.mock import patch, MagicMock
from detection.dual import DualInferenceDetector
from configs.constants import EMERGENCY_CLASS_OFFSET

class MockBox:
    def __init__(self, xyxy, cls, conf):
        class TensorMock:
            def __init__(self, val):
                self.val = val
            def cpu(self): return self
            def numpy(self): return np.array(self.val)
        
        self.xyxy = [TensorMock(xyxy)]
        self.cls = [TensorMock(cls)]
        self.conf = [TensorMock(conf)]

class MockResult:
    def __init__(self, boxes):
        self.boxes = boxes

class TestDualInferenceDetector(unittest.TestCase):
    @patch('detection.dual.YOLO')
    def setUp(self, mock_yolo_class):
        self.mock_yolo_class = mock_yolo_class
        # Make YOLO() return a new mock each time it is called
        def yolo_side_effect(*args, **kwargs):
            return MagicMock()
        mock_yolo_class.side_effect = yolo_side_effect

        self.detector = DualInferenceDetector(
            traffic_weights="dummy_traffic.pt",
            emergency_weights="dummy_emergency.pt",
            max_dim=640,
            traffic_conf=0.25,
            emergency_conf=0.6,
            dup_iou_thresh=0.5
        )
        self.mock_traffic = self.detector.traffic_model
        self.mock_emergency = self.detector.emergency_model

    def test_1_only_traffic(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.mock_traffic.return_value = [MockResult([MockBox([10, 10, 50, 50], 2, 0.8)])]
        self.mock_emergency.return_value = [MockResult([])]
        
        dets = self.detector.detect(frame)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["category_id"], 2)
        self.assertFalse(dets[0]["emergency"])

    def test_2_ambulance_parked_among_cars(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.mock_traffic.return_value = [MockResult([
            MockBox([10, 10, 50, 50], 2, 0.8),
            MockBox([100, 100, 200, 200], 5, 0.6)
        ])]
        self.mock_emergency.return_value = [MockResult([
            MockBox([100, 100, 200, 200], 0, 0.9)
        ])]
        self.detector._frame_count = 9
        dets = self.detector.detect(frame)
        self.assertEqual(len(dets), 2)
        categories = {d["category_id"] for d in dets}
        self.assertIn(2, categories)
        self.assertIn(EMERGENCY_CLASS_OFFSET + 0, categories)
        self.assertNotIn(5, categories)

    def test_3_corrupt_black_frame(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.mock_traffic.return_value = [MockResult([])]
        self.mock_emergency.return_value = [MockResult([])]
        
        dets = self.detector.detect(frame)
        self.assertEqual(dets, [])

    def test_4_force_emergency_model_to_throw(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.mock_traffic.return_value = [MockResult([MockBox([10, 10, 50, 50], 2, 0.8)])]
        self.mock_emergency.side_effect = Exception("Simulated CUDA OOM")
        self.detector._frame_count = 9
        dets = self.detector.detect(frame)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["category_id"], 2)

    def test_5_4k_input_frame(self):
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
        self.mock_traffic.return_value = [MockResult([MockBox([10, 10, 70, 70], 2, 0.8)])]
        self.mock_emergency.return_value = [MockResult([])]
        
        dets = self.detector.detect(frame)
        self.assertEqual(len(dets), 1)
        self.assertAlmostEqual(dets[0]["bbox"][0], 60.0)
        self.assertAlmostEqual(dets[0]["bbox"][1], 60.0)
        self.assertAlmostEqual(dets[0]["bbox"][2], 360.0)
        self.assertAlmostEqual(dets[0]["bbox"][3], 360.0)

    def test_6_two_emergency_vehicles_overlapping(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.mock_traffic.return_value = [MockResult([])]
        self.mock_emergency.return_value = [MockResult([
            MockBox([100, 100, 200, 200], 0, 0.9),
            MockBox([120, 120, 220, 220], 1, 0.85)
        ])]
        self.detector._frame_count = 9
        dets = self.detector.detect(frame)
        self.assertEqual(len(dets), 2)
        categories = {d["category_id"] for d in dets}
        self.assertIn(EMERGENCY_CLASS_OFFSET + 0, categories)
        self.assertIn(EMERGENCY_CLASS_OFFSET + 1, categories)

    def test_7_confidence_threshold_sanity(self):
        import yaml
        with open("configs/models.yaml", "r") as f:
            cfg = yaml.safe_load(f)["backbones"]["dual_inference"]
        self.assertGreater(cfg["emergency_conf"], cfg["traffic_conf"])
        self.assertEqual(self.detector.emergency_conf, 0.6)
        self.assertEqual(self.detector.traffic_conf, 0.25)

    def test_8_load_test(self):
        self.assertEqual(self.mock_yolo_class.call_count, 2)
        
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.mock_traffic.return_value = [MockResult([])]
        self.mock_emergency.return_value = [MockResult([])]
        
        for _ in range(50):
            self.detector.detect(frame)
            
        self.assertEqual(self.mock_yolo_class.call_count, 2)

if __name__ == '__main__':
    unittest.main()
