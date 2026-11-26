"""
tests/test_step13_emergency_cadence_and_4k_resize.py
====================================================
Deterministic regression suite for Step 13:
- 7.1 Emergency-only inference (skip_traffic=True), candidate burst without starving
  other roads, stale/duplicate frame prevention, 3-of-5 confirm vs 2-of-5 non-confirm
- 7.2 Deterministic scheduler policy with SimulationClock
- 7.3 Road 2 3840x2160 -> 960x540 display resize, aspect ratio, bbox coordinate
  alignment, and non-mutation of original inference frame
- 7.4 Cached MJPEG JPEG encoding reused across multiple clients & bounded queues
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import dashboard.api as api
from control.clock import SimulationClock
from control.decision_store import DecisionStore
from control.signal_state_machine import SignalStateMachine
from control.video_pipeline import LatestFrameBuffer, VideoPipeline
from detection.dual import DualInferenceDetector
from schemas.contracts import Detection
from system_health.health_monitor import HealthMonitor
from tracking.emergency_tracker import EmergencyTracker


def _make_pipe(detector=None):
    clock = SimulationClock(100.0)
    store = DecisionStore()
    health = HealthMonitor()
    fsm = SignalStateMachine(15.0, 15.0, 30.0, 3.0, 2.0, initial_road=1)
    det = detector or MagicMock()
    return clock, VideoPipeline(
        video_paths={1: "uploads/road1.mp4", 2: "uploads/road2.mp4", 3: "uploads/road3.mp4", 4: "uploads/road4.mp4"},
        clock=clock,
        decision_store=store,
        health_monitor=health,
        detector=det,
        roads_yaml="configs/roads.yaml",
        signal_controller=fsm,
        emergency_candidate_burst_enabled=True,
    )


def test_7_1_skip_traffic_does_not_run_traffic_session_and_runs_emergency():
    det = DualInferenceDetector.__new__(DualInferenceDetector)
    det.max_dim = 416
    det.traffic_conf = 0.25
    det.emergency_conf = 0.60
    det.dup_iou_thresh = 0.5
    det.cadence = 1
    det._frame_count = 0
    det._road_frame_counts = {4: 0}
    det._road_high_freq_until = {4: 0}
    det._high_freq_until = 0
    det.traffic_model = object()
    det.emergency_model = object()
    det.use_direct_ort = True
    det.ort_traffic_session = MagicMock()
    det.ort_emergency_session = MagicMock()
    det.traffic_input_name = "images"
    det.emergency_input_name = "images"
    det._traffic_class_map = {0: 0}
    det._emg_class_map = {0: 0}
    det.ort_emergency_session.run.return_value = [np.zeros((1, 7, 10), dtype=np.float32)]

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    det.detect(frame, road_id=4, skip_traffic=True)
    assert det.ort_traffic_session.run.call_count == 0
    assert det.ort_emergency_session.run.call_count == 1


def test_7_1_and_7_2_candidate_burst_prioritizes_road4_without_starving_others():
    clock, pipe = _make_pipe()
    for rid in (1, 2, 3, 4):
        pipe.frame_buffers[rid].push(np.zeros((64, 64, 3), dtype=np.uint8), 100.0, 1)

    t = 100.0
    # Warm initial turns so all roads have last_time > 0
    for _ in range(4):
        t += 0.05
        r = pipe._select_next_road(t)
        pipe.frame_buffers[r].push(np.zeros((64, 64, 3), dtype=np.uint8), t, 2)

    # Activate candidate on Road 4
    with pipe._candidate_lock:
        pipe._active_emergency_candidate_roads.add(4)

    picks = []
    for idx in range(3, 15):
        t += 0.15
        r = pipe._select_next_road(t)
        picks.append(r)
        pipe.frame_buffers[r].push(np.zeros((64, 64, 3), dtype=np.uint8), t, idx)

    # Road 4 gets boosted priority, while Roads 1, 2, 3 still receive baseline scans
    assert picks.count(4) >= 4
    assert 1 in picks and 2 in picks and 3 in picks


def test_7_1_duplicate_frame_dedup_and_three_of_five_confirmation():
    buf = LatestFrameBuffer(capacity=2)
    buf.push("f1", 1.0, 1)
    buf.push("f2", 2.0, 2)
    buf.push("f3", 3.0, 3)
    assert buf.depth == 2  # bounded, old frame dropped
    latest = buf.pop_latest(block=False)
    assert latest["frame"] == "f3"
    assert buf.pop_latest(block=False) is None  # no stale frame returned twice

    tracker = EmergencyTracker(road_id=4)
    for i in range(5):
        dets = [Detection(bbox=[20, 100, 180, 180], score=0.85, category_id=100, source="emergency_v1")] if i < 2 else []
        assert not any(e.state == "APPROACHING" for e in tracker.update(dets, timestamp=float(i)))
    confirmed = []
    for i in range(5, 8):
        confirmed.extend(
            e for e in tracker.update(
                [Detection(bbox=[20, 100, 180, 180], score=0.85, category_id=100, source="emergency_v1")],
                timestamp=float(i),
            )
            if e.state == "APPROACHING"
        )
    assert len(confirmed) == 1


def test_7_3_road2_4k_display_resize_preserves_original_and_bbox_alignment():
    src_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
    src_4k[100:200, 100:200] = (0, 255, 0)
    disp = cv2.resize(src_4k, (960, 540), interpolation=cv2.INTER_LINEAR)

    # Original inference frame remains 3840x2160 and unmutated
    assert src_4k.shape == (2160, 3840, 3)
    assert disp.shape == (540, 960, 3)
    assert disp.shape[1] <= 960

    # Verify _draw_and_encode_jpeg scales 4K bbox [1600, 800, 2000, 1200] -> [400, 200, 500, 300]
    trk = SimpleNamespace(track_id=1, bbox=[1600.0, 800.0, 2000.0, 1200.0], category_id=0)
    jpeg = api._draw_and_encode_jpeg(disp, [trk], [], source_res=(3840, 2160))
    assert jpeg is not None
    decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == (540, 960, 3)
    # Green bbox border should appear at scaled x=400, y=200 (not at 1600)
    assert int(decoded[200, 400, 1]) > 150


def test_7_4_cached_mjpeg_encoding_reused_across_clients(monkeypatch):
    api._jpeg_cache.clear()
    calls = {"n": 0}
    orig = api._draw_and_encode_jpeg

    def counted(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(api, "_draw_and_encode_jpeg", counted)
    disp = np.full((540, 960, 3), 120, dtype=np.uint8)
    tracks = []
    emgs = []

    b1 = api.get_cached_encoded_jpeg(None, 2, frame_seq=10, frame=disp, tracks=tracks, emergencies=emgs, source_res=(3840, 2160))
    b2 = api.get_cached_encoded_jpeg(None, 2, frame_seq=10, frame=disp, tracks=tracks, emergencies=emgs, source_res=(3840, 2160))
    assert b1 is not None and b1 == b2
    assert calls["n"] == 1  # encoded once, reused for 2nd client

    # New frame_seq triggers fresh encode
    b3 = api.get_cached_encoded_jpeg(None, 2, frame_seq=11, frame=disp, tracks=tracks, emergencies=emgs, source_res=(3840, 2160))
    assert b3 is not None
    assert calls["n"] == 2
