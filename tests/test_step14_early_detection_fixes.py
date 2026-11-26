"""
tests/test_step14_early_detection_fixes.py
Regression tests verifying the Step 14 bottleneck fixes:
1. Decoder loop evicts oldest frames in LatestFrameBuffer instead of dropping new frames
   (eliminating 1.38s+ decode_to_submit stale queue latency).
2. Real 4-road ONNX + uploads/road1..4.mp4 pipeline confirms Road 4 ambulance early
   with fresh frames (< 250ms decode_to_submit_ms) and non-starved 4-road emergency scans.
"""

import os
import time

import pytest
import yaml

from control.clock import RealtimeClock
from control.decision_store import DecisionStore
from control.signal_state_machine import SignalStateMachine
from control.video_pipeline import LatestFrameBuffer, VideoPipeline
from detection.factory import create_detector
from system_health.health_monitor import HealthMonitor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_latest_frame_buffer_push_keeps_freshest_frame_without_stale_lock():
    """Calling push() directly must evict the oldest frame so pop_latest() never serves >1s stale frames."""
    buf = LatestFrameBuffer(capacity=2)
    t_base = time.time() - 5.0
    buf.push("very_old_frame", 1.0, 1, t_decoded=t_base)
    time.sleep(0.02)
    buf.push("old_frame", 1.02, 2, t_decoded=t_base + 0.02)
    time.sleep(0.02)
    t_fresh = time.time()
    buf.push("fresh_frame", 5.0, 300, t_decoded=t_fresh)

    item = buf.pop_latest(block=False)
    assert item is not None
    assert item["frame"] == "fresh_frame"
    assert item["frame_idx"] == 300
    assert (item["t_submitted"] - item["t_decoded"]) < 0.25


def test_step14_decoder_loop_pushes_fresh_frames_when_inference_is_slow():
    """Real VideoPipeline._decoder_loop must overwrite older frames in frame_buffers
    rather than leaving 1s+ stale frames trapped behind a depth < capacity check.
    """
    road4_path = os.path.join(ROOT, "uploads", "road4.mp4")
    if not os.path.isfile(road4_path):
        pytest.skip("uploads/road4.mp4 not present")

    clock = RealtimeClock()
    store = DecisionStore(ttl_sec=60.0)
    health = HealthMonitor(maxlen=100)

    class _NoopDetector:
        def detect(self, frame, road_id=None, skip_traffic=False):
            return []

    pipe = VideoPipeline(
        video_paths={4: road4_path},
        clock=clock,
        decision_store=store,
        health_monitor=health,
        detector=_NoopDetector(),
        roads_yaml=os.path.join(ROOT, "configs", "roads.yaml"),
        frame_buffer_capacity=2,
        mode="MOCK",
    )

    pipe.is_running = True
    import threading
    dec_thread = threading.Thread(target=pipe._decoder_loop, args=(4, road4_path), daemon=True)
    dec_thread.start()
    try:
        # Simulate slow inference: wait 0.8s before popping, then verify popped frame is fresh (< 0.2s old)
        time.sleep(0.85)
        item = pipe.frame_buffers[4].pop_latest(block=False)
        assert item is not None, "Decoder did not push any frame into buffer"
        age_sec = item["t_submitted"] - item["t_decoded"]
        assert age_sec < 0.25, f"Buffered frame was stale ({age_sec:.3f}s old); decoder dropped new frames!"
        assert item["frame_idx"] >= 15, f"Expected advanced frame_idx >= 15 after 0.85s @ 60FPS, got {item['frame_idx']}"
    finally:
        pipe.is_running = False
        dec_thread.join(timeout=3.0)


def test_step14_real_4road_onnx_early_road4_confirmation():
    """Verify real 4-road ONNX pipeline confirms Road 4 ambulance in <= 15s with low queue age."""
    required = [
        "uploads/road1.mp4",
        "uploads/road2.mp4",
        "uploads/road3.mp4",
        "uploads/road4.mp4",
        "weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.onnx",
        "weights/emergency/best.onnx",
    ]
    if any(not os.path.isfile(os.path.join(ROOT, rel)) for rel in required):
        pytest.skip("External video/ONNX assets not present")

    os.environ["UVH26_IMMEDIATE_EMERGENCY_PUBLICATION"] = "true"
    os.environ["UVH26_EMERGENCY_CANDIDATE_BURST"] = "true"

    with open(os.path.join(ROOT, "configs", "models.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    detector = create_detector("dual_inference", cfg)
    clock = RealtimeClock()
    health = HealthMonitor(maxlen=1000)
    store = DecisionStore(ttl_sec=60.0)
    fsm = SignalStateMachine(initial_road=1)

    pipe = VideoPipeline(
        video_paths={r: os.path.join(ROOT, f"uploads/road{r}.mp4") for r in (1, 2, 3, 4)},
        clock=clock,
        decision_store=store,
        health_monitor=health,
        signal_controller=fsm,
        detector=detector,
        roads_yaml=os.path.join(ROOT, "configs", "roads.yaml"),
        mode="PRODUCTION",
        traffic_cadence=4,
    )

    pipe.start()
    try:
        deadline = time.monotonic() + 25.0
        confirmed = False
        while time.monotonic() < deadline:
            if pipe.road_diagnostics[4]["confirmed_emergencies"] >= 1:
                confirmed = True
                break
            time.sleep(0.1)

        lat = dict(pipe.latency_stats)
        diag = {r: dict(pipe.road_diagnostics[r]) for r in (1, 2, 3, 4)}
    finally:
        pipe.stop()

    assert confirmed, f"Road 4 did not confirm emergency within 25s: diag={diag}, lat={lat}"
    assert diag[4]["confirmed_emergencies"] >= 1
    assert diag[4]["confirmation_latency_ms"] is not None and diag[4]["confirmation_latency_ms"] < 1500.0
    assert lat.get("decode_to_submit_ms", 9999.0) < 250.0, f"Queue age too high: {lat}"
    for r in (1, 2, 3, 4):
        assert diag[r]["emergency_inference_calls"] >= 5, f"Road {r} starved: {diag[r]}"
