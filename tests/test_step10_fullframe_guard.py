"""
tests/test_step10_fullframe_guard.py
====================================
Step 10B regression tests for the Emergency-V1 full-frame geometric guard
(MAX_EMERGENCY_BOX_AREA_RATIO = 0.99) and candidate-scheduling independence.
"""
from __future__ import annotations

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from control.clock import SimulationClock
from control.decision_store import DecisionStore
from control.signal_state_machine import SignalStateMachine, GREEN
from control.video_pipeline import VideoPipeline
from detection.dual import (
    MAX_EMERGENCY_BOX_AREA_RATIO,
    DualInferenceDetector,
    is_valid_emergency_geometry,
)
from schemas.contracts import Detection
from system_health.health_monitor import NullHealthMonitor
from tracking.emergency_tracker import EmergencyTracker


def _det_dict(bbox, category_id=102, score=0.73, source="emergency_v1", emergency=True):
    return {
        "bbox": list(bbox),
        "category_id": category_id,
        "score": score,
        "source": source,
        "emergency": emergency,
    }


def _make_ort_detector(emergency_conf=0.60, cadence=1):
    """Create a DualInferenceDetector with mocked ORT sessions exercising the real
    _detect_direct_ort + _decode_ort_output + geometric guard path."""
    with patch("detection.dual.YOLO"):
        det = DualInferenceDetector(
            traffic_weights="dummy_t.pt",
            emergency_weights="dummy_e.pt",
            max_dim=416,
            traffic_conf=0.25,
            emergency_conf=emergency_conf,
            cadence=cadence,
        )
    det.traffic_model = object()
    det.emergency_model = object()
    det.use_direct_ort = True
    det.traffic_input_name = "images"
    det.emergency_input_name = "images"
    det.ort_traffic_session = MagicMock()
    det.ort_traffic_session.run.return_value = [np.zeros((1, 18, 1), dtype=np.float32)]
    det.ort_emergency_session = MagicMock()
    return det


def _make_ort_raw_output(cx, cy, bw, bh, cls_idx, conf, num_classes=3):
    """Build [1, 4 + num_classes, 1] raw YOLO ONNX tensor matching _decode_ort_output."""
    arr = np.zeros((1, 4 + num_classes, 1), dtype=np.float32)
    arr[0, 0, 0] = cx
    arr[0, 1, 0] = cy
    arr[0, 2, 0] = bw
    arr[0, 3, 0] = bh
    arr[0, 4 + cls_idx, 0] = conf
    return [arr]


# ---------------------------------------------------------------------------
# 1. Geometry Boundary Unit Tests (12 required cases)
# ---------------------------------------------------------------------------


def test_geometry_boundary_cases_all_12():
    orig_w, orig_h = 640, 360
    frame_area = orig_w * orig_h  # 230,400

    # 99.5% frame-area box -> REJECT
    w_995 = math.sqrt(0.995) * orig_w
    h_995 = math.sqrt(0.995) * orig_h
    assert is_valid_emergency_geometry(_det_dict([1.5, 0.0, w_995, h_995]), orig_w, orig_h) is False

    # 99.1% frame-area box -> REJECT
    assert is_valid_emergency_geometry(_det_dict([0.0, 0.0, 0.991 * orig_w, orig_h]), orig_w, orig_h) is False

    # Exactly 99.0% frame-area box -> ACCEPT (inclusive boundary)
    assert MAX_EMERGENCY_BOX_AREA_RATIO == 0.99
    assert is_valid_emergency_geometry(_det_dict([0.0, 0.0, 0.99 * orig_w, orig_h]), orig_w, orig_h) is True

    # 98.9% frame-area box -> ACCEPT
    assert is_valid_emergency_geometry(_det_dict([0.0, 0.0, 0.989 * orig_w, orig_h]), orig_w, orig_h) is True

    # 98.23% Road 4 close-up peak box (480x864 native frame) -> ACCEPT
    assert is_valid_emergency_geometry(_det_dict([4.2, 0.0, 471.5, 864.0], category_id=100), 480, 864) is True

    # ~25% ambulance box -> ACCEPT
    assert is_valid_emergency_geometry(_det_dict([10.0, 50.0, 320.0, 180.0], category_id=100), orig_w, orig_h) is True

    # Partially out-of-frame box: clamp first, then evaluate
    # Raw box: [-20, 0, 650, 360] -> after clamp [0, 0, 630, 360] -> 630/640 = 0.984375 <= 0.99 -> ACCEPT
    partial_ok = _det_dict([-20.0, 0.0, 650.0, 360.0])
    assert is_valid_emergency_geometry(partial_ok, orig_w, orig_h) is True
    assert partial_ok["bbox"] == [0.0, 0.0, 630.0, 360.0]

    # Partially out-of-frame box that still exceeds 99% after clamping -> REJECT
    partial_bad = _det_dict([-20.0, -10.0, 660.0, 370.0])
    assert is_valid_emergency_geometry(partial_bad, orig_w, orig_h) is False

    # Zero-area box -> REJECT
    assert is_valid_emergency_geometry(_det_dict([10.0, 10.0, 0.0, 100.0]), orig_w, orig_h) is False
    assert is_valid_emergency_geometry(_det_dict([10.0, 10.0, 100.0, 0.0]), orig_w, orig_h) is False

    # Negative-area box -> REJECT
    assert is_valid_emergency_geometry(_det_dict([10.0, 10.0, -50.0, 100.0]), orig_w, orig_h) is False
    assert is_valid_emergency_geometry(_det_dict([10.0, 10.0, 50.0, -100.0]), orig_w, orig_h) is False

    # NaN coordinates -> REJECT
    assert is_valid_emergency_geometry(_det_dict([float("nan"), 10.0, 100.0, 100.0]), orig_w, orig_h) is False
    assert is_valid_emergency_geometry(_det_dict([10.0, 10.0, float("nan"), 100.0]), orig_w, orig_h) is False

    # Infinite coordinates -> REJECT
    assert is_valid_emergency_geometry(_det_dict([float("inf"), 10.0, 100.0, 100.0]), orig_w, orig_h) is False
    assert is_valid_emergency_geometry(_det_dict([10.0, 10.0, float("-inf"), 100.0]), orig_w, orig_h) is False

    # Invalid original frame dimensions -> REJECT safely
    assert is_valid_emergency_geometry(_det_dict([10.0, 10.0, 50.0, 50.0]), 0, 360) is False
    assert is_valid_emergency_geometry(_det_dict([10.0, 10.0, 50.0, 50.0]), 640, -10) is False
    assert is_valid_emergency_geometry(_det_dict([10.0, 10.0, 50.0, 50.0]), float("nan"), 360) is False
    assert is_valid_emergency_geometry(_det_dict([10.0, 10.0, 50.0, 50.0]), True, 360) is False


@pytest.mark.parametrize("category_id", [100, 101, 102])
def test_guard_applies_to_all_canonical_emergency_classes(category_id):
    # 99.5% box rejected for Ambulance (100), Fire Engine (101), Police Vehicle (102)
    assert is_valid_emergency_geometry(
        _det_dict([0.0, 0.0, 638.0, 359.0], category_id=category_id), 640, 360
    ) is False
    # Valid 25% box accepted for all three classes
    assert is_valid_emergency_geometry(
        _det_dict([50.0, 50.0, 320.0, 180.0], category_id=category_id), 640, 360
    ) is True


def test_guard_does_not_alter_normal_traffic_yolo_path():
    """Traffic YOLO detections >85% area must NOT be filtered by the emergency guard."""
    det = _make_ort_detector(emergency_conf=0.60, cadence=1)
    # 640x360 letterboxed to 416x416: r = 416/640 = 0.65, resized 416x234, top=91
    # Full-frame traffic box: cx=208, cy=208, bw=414, bh=232
    traffic_arr = _make_ort_raw_output(208.0, 208.0, 414.0, 232.0, cls_idx=4, conf=0.85, num_classes=14)
    det.ort_traffic_session.run.return_value = traffic_arr
    det.ort_emergency_session.run.return_value = [np.zeros((1, 7, 1), dtype=np.float32)]

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    res = det.detect(frame, road_id=1, skip_traffic=False)
    traffic_res = [d for d in res if d.get("source") == "uvh26"]
    assert len(traffic_res) == 1
    assert traffic_res[0]["category_id"] == 4


# ---------------------------------------------------------------------------
# 2. Direct-ORT Guard Ordering & Candidate Scheduling Independence
# ---------------------------------------------------------------------------


def test_fullframe_rejected_before_high_freq_activation_and_output():
    """99.5%-area emergency detection at conf=0.73 must be rejected BEFORE
    updating _road_high_freq_until and BEFORE output emission."""
    det = _make_ort_detector(emergency_conf=0.60, cadence=5)
    # On 640x360 frame (max_dim=416): scale=416/640=0.65 -> rw=416, rh=234, r=1.0, left=0, top=91
    # Full-frame box in letterbox space: cx=208, cy=208, bw=415.5, bh=233.5 (>99.5% area)
    det.ort_emergency_session.run.return_value = _make_ort_raw_output(
        208.0, 208.0, 415.5, 233.5, cls_idx=2, conf=0.73, num_classes=3
    )

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    # Trigger on frame 5 (cnt % 5 == 0)
    for _ in range(5):
        res = det.detect(frame, road_id=1, skip_traffic=True)

    assert res == []
    # Critical: _road_high_freq_until MUST remain 0 (not extended to 5 + 15 = 20)
    assert det._road_high_freq_until[1] == 0


def test_valid_subthreshold_candidate_triggers_high_freq_and_tracker_window():
    """1. Valid 0.25-conf box triggers candidate scheduling (_road_high_freq_until).
    2. Same detection retains attributes when fed to EmergencyTracker and ages window
       without counting as a qualifying confirmation hit.
    3. Three valid 0.73-conf detections confirm APPROACHING within 5 observations."""
    det = _make_ort_detector(emergency_conf=0.60, cadence=5)
    # Small ~20% box in letterbox space: cx=208, cy=208, bw=180, bh=100
    det.ort_emergency_session.run.return_value = _make_ort_raw_output(
        208.0, 208.0, 180.0, 100.0, cls_idx=0, conf=0.25, num_classes=3
    )
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    for _ in range(5):
        det.detect(frame, road_id=4, skip_traffic=True)

    # Candidate scheduling path activated!
    assert det._road_high_freq_until[4] == 20

    # Verify EmergencyTracker semantics for valid sub-threshold vs qualifying detections
    trk = EmergencyTracker(road_id=4, window_size=5, confirm_hits=3, iou_thresh=0.3)
    sub_det = Detection(bbox=[50.0, 50.0, 160.0, 100.0], category_id=100, score=0.25, source="emergency_v1", emergency=True)
    qual_det = Detection(bbox=[50.0, 50.0, 160.0, 100.0], category_id=100, score=0.73, source="emergency_v1", emergency=True)

    # Sub-threshold hits never confirm
    assert trk.update([sub_det], timestamp=1.0) == []
    assert trk.update([sub_det], timestamp=1.1) == []
    # 1 qualifying + 1 sub-threshold + 2 qualifying within 5 obs -> CONFIRMS
    assert trk.update([qual_det], timestamp=1.2) == []
    assert trk.update([sub_det], timestamp=1.3) == []
    assert trk.update([qual_det], timestamp=1.4) == []
    evts = trk.update([qual_det], timestamp=1.5)
    assert any(e.state == "APPROACHING" for e in evts)


def test_end_to_end_fullframe_guard_blocks_publication_and_preemption(monkeypatch):
    """Full-frame 99.5% 0.73-conf Road 1 detection cannot activate candidate scheduling,
    publish to DecisionStore, or initiate signal preemption; valid Road 4 ambulance still confirms."""
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")
    monkeypatch.setenv("UVH26_EMERGENCY_CANDIDATE_BURST", "true")

    det = _make_ort_detector(emergency_conf=0.60, cadence=1)
    clock = SimulationClock(0.0)
    store = DecisionStore(ttl_sec=60.0)
    fsm = SignalStateMachine(15.0, 15.0, 30.0, 3.0, 2.0, initial_road=1)
    pipe = VideoPipeline(
        video_paths={1: "d1", 2: "d2", 3: "d3", 4: "d4"},
        clock=clock,
        decision_store=store,
        health_monitor=NullHealthMonitor(),
        detector=det,
        roads_yaml="configs/roads.yaml",
        signal_controller=fsm,
        emergency_candidate_burst_enabled=True,
    )

    # Road 1 gets 5 consecutive ~99.6%-area full-frame 0.73 Police Vehicle raw ORT detections
    det.ort_emergency_session.run.return_value = _make_ort_raw_output(
        208.0, 208.0, 415.5, 233.5, cls_idx=2, conf=0.73, num_classes=3
    )
    f1 = np.zeros((360, 640, 3), dtype=np.uint8)
    for i in range(5):
        out = pipe.process_workers[1].detect(f1, det, skip_traffic=True)
        assert out == []
        evts = pipe.process_workers[1].emergency_tracker.update(out, timestamp=1.0 + i * 0.1)
        assert evts == []

    assert det._road_high_freq_until[1] == 0
    assert store.get_immediate_emergencies() == []
    assert fsm.state == GREEN
    assert fsm.active_road == 1

    # Valid ~25% Road 4 Ambulance (conf=0.73) passes guard and confirms in 3 hits
    # 480x864 -> max_dim=416 -> scale=416/864=0.48148 -> rw=231, rh=416, left=92, top=0
    # Box in letterbox ~ 115x190 (~24% of frame)
    det.ort_emergency_session.run.return_value = _make_ort_raw_output(
        208.0, 208.0, 115.0, 190.0, cls_idx=0, conf=0.73, num_classes=3
    )
    f4 = np.zeros((864, 480, 3), dtype=np.uint8)
    confirmed = []
    for i in range(3):
        out4 = pipe.process_workers[4].detect(f4, det, skip_traffic=True)
        assert len(out4) == 1
        assert out4[0].category_id == 100
        confirmed.extend(pipe.process_workers[4].emergency_tracker.update(out4, timestamp=2.0 + i * 0.1))
    assert any(e.state == "APPROACHING" and e.road_id == 4 for e in confirmed)
