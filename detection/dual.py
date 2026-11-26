"""
detection/dual.py
=================
Dual-inference detector combining:
1. Traffic vehicle detector (YOLOv11-S ONNX)
2. Emergency vehicle detector (best.onnx)

Optimizations:
- Direct ONNX Runtime execution engine with tuned intra-op thread allocation
- Single shared letterbox preprocessing for both models
- Vectorized NumPy box decoding & OpenCV NMS (eliminating PyTorch tensor overhead)
- Seamless fallback to Ultralytics wrapper when running unit tests with mocks or .pt files
"""

import math
import os
import logging
from collections import defaultdict
from typing import Optional, List, Dict, Any
import numpy as np
import cv2
import torch
from ultralytics import YOLO
from detection.base import BaseDetector
from configs.constants import EMERGENCY_CLASS_OFFSET

torch.set_num_threads(4)
# Keep OpenCV single-threaded per worker to prevent 12-thread pool thrashing against ORT intra-op threads
cv2.setNumThreads(1)

logger = logging.getLogger(__name__)

VALID_EMERGENCY_CATEGORY_IDS = (100, 101, 102)

# Maximum permitted Emergency-V1 bounding-box area ratio relative to original frame area.
# Recalibrated to 0.99 in Step 10B based on empirical separation between Road 4
# close-up ambulance detections (max 0.9823) and Road 1 full-frame false positives
# (min 0.9957). Boundary is inclusive (<= 0.99 ACCEPT, > 0.99 REJECT).
MAX_EMERGENCY_BOX_AREA_RATIO = 0.99


def is_valid_emergency_geometry(det: Any, orig_w: int, orig_h: int) -> bool:
    """Validate an emergency detection bounding box against native frame dimensions.

    Expects ``det["bbox"]`` in ``[x, y, w, h]`` format mapped to original frame
    coordinates ``(orig_w, orig_h)``. Clamps coordinates to ``[0, orig_w]`` and
    ``[0, orig_h]``, updates ``det["bbox"]`` in-place when valid, and rejects
    malformed, non-finite, zero/negative-area, or oversized (``ratio > 0.99``) boxes.
    """
    if (
        isinstance(orig_w, bool)
        or isinstance(orig_h, bool)
        or not isinstance(orig_w, (int, float, np.number))
        or not isinstance(orig_h, (int, float, np.number))
    ):
        return False
    ow = float(orig_w)
    oh = float(orig_h)
    if not (math.isfinite(ow) and math.isfinite(oh)) or ow <= 0.0 or oh <= 0.0:
        return False

    if not isinstance(det, dict):
        return False
    bbox = det.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False

    vals: list[float] = []
    for v in bbox:
        if isinstance(v, bool) or not isinstance(v, (int, float, np.number)):
            return False
        fv = float(v)
        if not math.isfinite(fv):
            return False
        vals.append(fv)

    bx, by, bw, bh = vals
    if bw <= 0.0 or bh <= 0.0:
        return False

    x1 = bx
    y1 = by
    x2 = bx + bw
    y2 = by + bh
    if not (math.isfinite(x2) and math.isfinite(y2)):
        return False

    # Clamp to native frame bounds before area calculation
    cx1 = max(0.0, min(ow, x1))
    cy1 = max(0.0, min(oh, y1))
    cx2 = max(0.0, min(ow, x2))
    cy2 = max(0.0, min(oh, y2))

    cw = cx2 - cx1
    ch = cy2 - cy1
    if not (math.isfinite(cw) and math.isfinite(ch)) or cw <= 0.0 or ch <= 0.0:
        return False

    area = cw * ch
    frame_area = ow * oh
    if not (math.isfinite(area) and math.isfinite(frame_area)) or frame_area <= 0.0:
        return False

    box_area_ratio = area / frame_area
    if not math.isfinite(box_area_ratio) or box_area_ratio > MAX_EMERGENCY_BOX_AREA_RATIO:
        return False

    det["bbox"] = [cx1, cy1, cw, ch]
    return True


def is_valid_emergency_candidate(det: Any) -> bool:
    """Strict gate for emergency candidate scheduling acceleration.

    Requires raw detection dict from ``emergency_v1`` with canonical
    category ID (100=ambulance, 101=fire_engine, 102=police),
    hint confidence >= 0.15, and explicit ``emergency is True``.
    """
    if not isinstance(det, dict):
        return False
    if det.get("source") != "emergency_v1":
        return False
    if det.get("category_id") not in VALID_EMERGENCY_CATEGORY_IDS:
        return False
    score = det.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or score < 0.15:
        return False
    if det.get("emergency") is not True:
        return False
    return True


class DualInferenceDetector(BaseDetector):
    def __init__(
        self,
        traffic_weights: str,
        emergency_weights: str,
        max_dim: int = 640,
        traffic_conf: float = 0.25,
        emergency_conf: float = 0.45,
        dup_iou_thresh: float = 0.5,
        cadence: int = 5,
    ):
        self.traffic_weights = traffic_weights
        self.emergency_weights = emergency_weights
        self.max_dim = max_dim
        self.traffic_conf = traffic_conf
        self.emergency_conf = emergency_conf
        self.dup_iou_thresh = dup_iou_thresh
        self.cadence = cadence
        self._frame_count = 0
        self._high_freq_until = 0

        # Maintain Ultralytics model instances for fallback and mock compatibility
        self.traffic_model = YOLO(traffic_weights)

        onnx_weights = emergency_weights.rsplit('.', 1)[0] + '.onnx'
        if os.path.exists(onnx_weights) and not emergency_weights.startswith('dummy'):
            logger.info(f"[DualInferenceDetector] Loading optimized ONNX emergency model: {onnx_weights}")
            self.emergency_model = YOLO(onnx_weights, task="detect")
            self.emergency_onnx_path = onnx_weights
        else:
            self.emergency_model = YOLO(emergency_weights)
            self.emergency_onnx_path = None

        # Per-road frame counter and high-frequency window for independent cadence
        self._road_frame_counts = defaultdict(int)
        self._road_high_freq_until = defaultdict(int)

        # Health and status tracking
        self.last_emergency_ran = False
        self.last_emergency_success = True
        self.last_emergency_exception: Optional[Exception] = None

        # Direct ONNX Runtime engine initialization
        self.use_direct_ort = False
        self.ort_traffic_session = None
        self.ort_emergency_session = None
        self.traffic_input_name = None
        self.emergency_input_name = None

        self._init_direct_ort()

    def _init_direct_ort(self):
        """Initialize direct ONNX Runtime sessions for production ONNX weights."""
        traffic_onnx = self.traffic_weights if self.traffic_weights.endswith(".onnx") else None
        emergency_onnx = self.emergency_onnx_path

        if (
            traffic_onnx
            and os.path.isfile(traffic_onnx)
            and not self.traffic_weights.startswith("dummy")
            and emergency_onnx
            and os.path.isfile(emergency_onnx)
            and not self.emergency_weights.startswith("dummy")
        ):
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                # 4 threads provides optimal throughput under full 4-road pipeline load
                opts.intra_op_num_threads = 4
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

                self.ort_traffic_session = ort.InferenceSession(
                    traffic_onnx, opts, providers=["CPUExecutionProvider"]
                )
                self.ort_emergency_session = ort.InferenceSession(
                    emergency_onnx, opts, providers=["CPUExecutionProvider"]
                )
                self.traffic_input_name = self.ort_traffic_session.get_inputs()[0].name
                self.emergency_input_name = self.ort_emergency_session.get_inputs()[0].name
                # Warm up ORT CPU memory arenas so Loop 1 emergency frames avoid cold-start stalls
                _warmup_blob = np.zeros((1, 3, 416, 416), dtype=np.float32)
                self.ort_traffic_session.run(None, {self.traffic_input_name: _warmup_blob})
                self.ort_emergency_session.run(None, {self.emergency_input_name: _warmup_blob})
                self.use_direct_ort = True
                logger.info(
                    "[DualInferenceDetector] Direct ONNX Runtime engine active (intra_threads=4, shared preprocessing)"
                )
            except Exception as e:
                logger.warning(
                    "[DualInferenceDetector] Direct ONNX Runtime init failed: %s. Using Ultralytics fallback.",
                    e
                )
                self.use_direct_ort = False

    def _resize(self, frame: np.ndarray):
        """Legacy resize method for fallback execution."""
        h, w = frame.shape[:2]
        scale = self.max_dim / max(h, w)
        if scale >= 1.0:
            return frame, 1.0
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(frame, (new_w, new_h))
        return resized, scale

    def _shared_preprocess(self, frame: np.ndarray):
        """Single shared letterbox preprocessing for both ONNX models."""
        h, w = frame.shape[:2]
        scale = self.max_dim / max(h, w)
        if scale < 1.0:
            new_w, new_h = int(w * scale), int(h * scale)
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            resized = frame
            scale = 1.0

        rh, rw = resized.shape[:2]
        target_dim = 416

        # Letterbox to target_dim preserving aspect ratio with pad value 114
        r = min(target_dim / rh, target_dim / rw)
        unpad_w, unpad_h = int(round(rw * r)), int(round(rh * r))
        dw = target_dim - unpad_w
        dh = target_dim - unpad_h
        top = int(round(dh / 2 - 0.1))
        bottom = dh - top
        left = int(round(dw / 2 - 0.1))
        right = dw - left

        if (rw, rh) != (unpad_w, unpad_h):
            lb_img = cv2.resize(resized, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
        else:
            lb_img = resized

        lb_img = cv2.copyMakeBorder(
            lb_img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )

        # BGR to RGB, HWC to CHW, float32, normalized to [0, 1]
        blob = lb_img[..., ::-1].transpose((2, 0, 1))[None].astype(np.float32) / 255.0
        return blob, scale, r, left, top, rw, rh

    def _decode_ort_output(
        self, outputs: list, conf_thresh: float, iou_thresh: float,
        scale: float, r: float, left: int, top: int, rw: int, rh: int,
        offset: int, source_name: str
    ) -> list:
        """Vectorized NumPy decoding and NMS for ONNX models."""
        preds = outputs[0][0].transpose(1, 0)  # [3549, C]
        boxes = preds[:, :4]
        scores = preds[:, 4:]

        class_ids = np.argmax(scores, axis=1)
        max_scores = scores[np.arange(len(scores)), class_ids]

        mask = max_scores >= conf_thresh
        if not np.any(mask):
            return []

        boxes = boxes[mask]
        class_ids = class_ids[mask]
        max_scores = max_scores[mask]

        cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = cx - bw / 2
        y1 = cy - bh / 2

        # Class-separated NMS on 416x416 letterbox coordinates (matches Ultralytics NMS exactly)
        max_wh = 7680.0
        c_offset = class_ids * max_wh
        nms_boxes = np.stack([x1 + c_offset, y1 + c_offset, bw, bh], axis=1)
        indices = cv2.dnn.NMSBoxes(
            bboxes=nms_boxes.tolist(),
            scores=max_scores.tolist(),
            score_threshold=float(conf_thresh),
            nms_threshold=float(iou_thresh)
        )

        if len(indices) == 0:
            return []

        indices = np.array(indices).flatten()

        dets = []
        for idx in indices:
            # Unpad and scale back to resized shape (rw, rh)
            bx1 = (x1[idx] - left) / r
            by1 = (y1[idx] - top) / r
            bx2 = (cx[idx] + bw[idx] / 2 - left) / r
            by2 = (cy[idx] + bh[idx] / 2 - top) / r

            # Clip to resized bounds
            bx1 = max(0.0, min(float(rw), float(bx1)))
            by1 = max(0.0, min(float(rh), float(by1)))
            bx2 = max(0.0, min(float(rw), float(bx2)))
            by2 = max(0.0, min(float(rh), float(by2)))

            cls_id = int(class_ids[idx])
            score = float(max_scores[idx])

            # Rescale back to native frame coords
            if scale != 1.0:
                bx1 /= scale
                by1 /= scale
                bx2 /= scale
                by2 /= scale

            dets.append({
                "bbox": [bx1, by1, bx2 - bx1, by2 - by1],
                "category_id": offset + cls_id,
                "score": score,
                "source": source_name,
                "emergency": offset >= EMERGENCY_CLASS_OFFSET
            })

        return dets

    def _run_model(self, model, frame, conf, offset, source_name):
        """Fallback prediction path using Ultralytics predictor."""
        try:
            res = model(frame, conf=conf, verbose=False)[0]
        except Exception as e:
            logger.error(f"[{source_name}] inference failed: {e}")
            if source_name == "emergency_v1":
                self.last_emergency_success = False
                self.last_emergency_exception = e
            return []
        if source_name == "emergency_v1":
            self.last_emergency_success = True
        dets = []
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            dets.append({
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "category_id": offset + int(box.cls[0].cpu().numpy()),
                "score": float(box.conf[0].cpu().numpy()),
                "source": source_name,
                "emergency": offset >= EMERGENCY_CLASS_OFFSET,
            })
        return dets

    @staticmethod
    def calculate_box_iou(a, b):
        ax1, ay1, aw, ah = a
        bx1, by1, bw, bh = b
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0

    def _suppress_duplicates(self, traffic_dets, emergency_dets):
        kept_traffic = []
        for t in traffic_dets:
            overlaps_emergency = any(
                self.calculate_box_iou(t["bbox"], e["bbox"]) > self.dup_iou_thresh
                for e in emergency_dets
            )
            if not overlaps_emergency:
                kept_traffic.append(t)
        return kept_traffic

    def _is_mocked(self) -> bool:
        """Check if models are mocked by unit tests."""
        return (
            hasattr(self.traffic_model, "_mock_return_value")
            or hasattr(self.emergency_model, "_mock_return_value")
            or "Mock" in type(self.traffic_model).__name__
            or "Mock" in type(self.emergency_model).__name__
        )

    def detect(
        self,
        frame: np.ndarray,
        road_id: Optional[int] = None,
        skip_traffic: bool = False,
    ) -> list:
        self._frame_count += 1

        # Cadence check
        if road_id is not None:
            self._road_frame_counts[road_id] += 1
            cnt = self._road_frame_counts[road_id]
            high_freq_until = self._road_high_freq_until[road_id]
            should_run_emergency = (self.cadence <= 1 or cnt % self.cadence == 0 or cnt < high_freq_until)
        else:
            cnt = self._frame_count
            should_run_emergency = (self.cadence <= 1 or self._frame_count % self.cadence == 0 or self._frame_count < self._high_freq_until)

        self.last_emergency_ran = should_run_emergency

        # Route to Direct ONNX Runtime engine if available and not mocked
        if self.use_direct_ort and not self._is_mocked():
            return self._detect_direct_ort(frame, road_id, cnt, should_run_emergency, skip_traffic=skip_traffic)

        # Fallback to original Ultralytics / mock path
        return self._detect_fallback(frame, road_id, cnt, should_run_emergency, skip_traffic=skip_traffic)

    def _detect_direct_ort(
        self,
        frame: np.ndarray,
        road_id: Optional[int],
        cnt: int,
        should_run_emergency: bool,
        skip_traffic: bool = False,
    ) -> list:
        """High-performance direct ONNX Runtime execution with shared preprocessing."""
        orig_h, orig_w = frame.shape[:2]
        blob, scale, r, left, top, rw, rh = self._shared_preprocess(frame)

        # 1. Traffic Inference (skipped when skip_traffic=True for asymmetric cadence / burst)
        traffic_dets = []
        if not skip_traffic:
            traffic_outputs = self.ort_traffic_session.run(None, {self.traffic_input_name: blob})
            traffic_dets = self._decode_ort_output(
                traffic_outputs, self.traffic_conf, 0.45, scale, r, left, top, rw, rh, 0, "uvh26"
            )

        # 2. Emergency Inference
        emergency_dets = []
        if should_run_emergency:
            try:
                emg_outputs = self.ort_emergency_session.run(None, {self.emergency_input_name: blob})
                raw_dets = self._decode_ort_output(
                    emg_outputs, min(self.emergency_conf, 0.15), 0.45, scale, r, left, top, rw, rh,
                    EMERGENCY_CLASS_OFFSET, "emergency_v1"
                )
                self.last_emergency_success = True

                for det in raw_dets:
                    # Apply full-frame geometric guard AFTER native coordinate mapping
                    # and BEFORE candidate-hint activation or emergency output emission.
                    if (
                        det.get("category_id") in VALID_EMERGENCY_CATEGORY_IDS
                        and not is_valid_emergency_geometry(det, orig_w, orig_h)
                    ):
                        continue
                    if is_valid_emergency_candidate(det):
                        if road_id is not None:
                            self._road_high_freq_until[road_id] = cnt + 15
                        else:
                            self._high_freq_until = self._frame_count + 15
                    if det["score"] >= self.emergency_conf:
                        emergency_dets.append(det)

                if emergency_dets:
                    logger.info(
                        "[EmergencyModel] Road %s frame=%d: %d emergency detections (conf >= %.2f)",
                        road_id, cnt, len(emergency_dets), self.emergency_conf
                    )
            except Exception as e:
                logger.error("[EmergencyModel] Direct ORT inference failed: %s", e)
                self.last_emergency_success = False
                self.last_emergency_exception = e

        if traffic_dets and emergency_dets:
            traffic_dets = self._suppress_duplicates(traffic_dets, emergency_dets)
        return traffic_dets + emergency_dets

    def _detect_fallback(
        self,
        frame: np.ndarray,
        road_id: Optional[int],
        cnt: int,
        should_run_emergency: bool,
        skip_traffic: bool = False,
    ) -> list:
        """Original execution path for mocks and non-ONNX models."""
        orig_h, orig_w = frame.shape[:2]
        resized, scale = self._resize(frame)
        traffic_dets = []
        if not skip_traffic:
            traffic_dets = self._run_model(
                self.traffic_model, resized, self.traffic_conf, 0, "uvh26"
            )
            if scale != 1.0:
                for d in traffic_dets:
                    x, y, w, h = d["bbox"]
                    d["bbox"] = [x / scale, y / scale, w / scale, h / scale]

        emergency_dets = []
        if should_run_emergency:
            raw_dets = self._run_model(
                self.emergency_model, resized, min(self.emergency_conf, 0.15),
                EMERGENCY_CLASS_OFFSET, "emergency_v1"
            )
            for det in raw_dets:
                if scale != 1.0:
                    x, y, w, h = det["bbox"]
                    det["bbox"] = [x / scale, y / scale, w / scale, h / scale]
                if (
                    det.get("category_id") in VALID_EMERGENCY_CATEGORY_IDS
                    and not is_valid_emergency_geometry(det, orig_w, orig_h)
                ):
                    continue
                if is_valid_emergency_candidate(det):
                    if road_id is not None:
                        self._road_high_freq_until[road_id] = cnt + 15
                    else:
                        self._high_freq_until = self._frame_count + 15
                if det["score"] >= self.emergency_conf:
                    emergency_dets.append(det)

            if emergency_dets:
                logger.info(
                    "[EmergencyModel] Road %s frame=%d: %d emergency detections (conf >= %.2f)",
                    road_id, cnt, len(emergency_dets), self.emergency_conf
                )

        if traffic_dets and emergency_dets:
            traffic_dets = self._suppress_duplicates(traffic_dets, emergency_dets)
        return traffic_dets + emergency_dets
