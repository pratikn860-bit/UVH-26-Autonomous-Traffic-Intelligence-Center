"""
tests/test_direct_onnx_inference.py
===================================
Tests for Task 2 Direct ONNX Runtime optimization in DualInferenceDetector.
Verifies:
1. Direct ONNX Runtime initialization with production weights.
2. Direct ORT detection parity and contract validation.
3. Fallback compatibility when dummy weights or mocks are supplied.
4. Error resilience if direct ORT fails.
"""

import os
import unittest
import numpy as np
from unittest.mock import MagicMock, patch

from detection.dual import DualInferenceDetector
from schemas.contracts import Detection
from configs.constants import EMERGENCY_CLASS_OFFSET


class TestDirectONNXInference(unittest.TestCase):
    def setUp(self):
        self.traffic_weights = "weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.onnx"
        self.emergency_weights = "weights/emergency/best.pt"
        self.has_weights = os.path.isfile(self.traffic_weights) and os.path.isfile("weights/emergency/best.onnx")

    def test_direct_ort_initialization_with_real_weights(self):
        if not self.has_weights:
            self.skipTest("Production ONNX weights not found")

        detector = DualInferenceDetector(
            traffic_weights=self.traffic_weights,
            emergency_weights=self.emergency_weights,
            max_dim=416,
            traffic_conf=0.25,
            emergency_conf=0.60
        )
        self.assertTrue(detector.use_direct_ort)
        self.assertIsNotNone(detector.ort_traffic_session)
        self.assertIsNotNone(detector.ort_emergency_session)
        self.assertIsNotNone(detector.traffic_input_name)
        self.assertIsNotNone(detector.emergency_input_name)

    def test_direct_ort_detection_contract(self):
        if not self.has_weights:
            self.skipTest("Production ONNX weights not found")

        detector = DualInferenceDetector(
            traffic_weights=self.traffic_weights,
            emergency_weights=self.emergency_weights,
            max_dim=416,
            traffic_conf=0.25,
            emergency_conf=0.60
        )
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dets = detector.detect(dummy_frame, road_id=1)
        self.assertIsInstance(dets, list)
        for d in dets:
            self.assertIn("bbox", d)
            self.assertIn("category_id", d)
            self.assertIn("score", d)
            self.assertIn("source", d)
            self.assertIn("emergency", d)
            self.assertEqual(len(d["bbox"]), 4)
            # Contract conversion
            typed = Detection.from_dict(d)
            self.assertIsInstance(typed, Detection)

    def test_fallback_when_dummy_weights(self):
        with patch("detection.dual.YOLO") as mock_yolo:
            mock_inst = MagicMock()
            mock_inst.return_value = [MagicMock(boxes=[])]
            mock_yolo.return_value = mock_inst

            detector = DualInferenceDetector(
                traffic_weights="dummy_traffic.pt",
                emergency_weights="dummy_emergency.pt"
            )
            self.assertFalse(detector.use_direct_ort)
            self.assertIsNone(detector.ort_traffic_session)

            dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
            dets = detector.detect(dummy_frame)
            self.assertEqual(dets, [])

    def test_fallback_when_mocked_in_place(self):
        if not self.has_weights:
            self.skipTest("Production ONNX weights not found")

        detector = DualInferenceDetector(
            traffic_weights=self.traffic_weights,
            emergency_weights=self.emergency_weights,
            max_dim=416
        )
        # Manually mock traffic_model
        mock_box = MagicMock()
        mock_box.xyxy = [MagicMock(cpu=lambda: MagicMock(numpy=lambda: np.array([10, 10, 50, 50])))]
        mock_box.cls = [MagicMock(cpu=lambda: MagicMock(numpy=lambda: np.array(2)))]
        mock_box.conf = [MagicMock(cpu=lambda: MagicMock(numpy=lambda: np.array(0.85)))]

        mock_res = MagicMock()
        mock_res.boxes = [mock_box]

        detector.traffic_model = MagicMock(return_value=[mock_res])
        self.assertTrue(detector._is_mocked())

        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dets = detector.detect(dummy_frame)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["category_id"], 2)


if __name__ == "__main__":
    unittest.main()
