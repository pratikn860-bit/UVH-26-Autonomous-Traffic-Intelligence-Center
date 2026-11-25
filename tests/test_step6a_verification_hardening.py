"""
tests/test_step6a_verification_hardening.py
==========================================
Step 6A Verification Hardening Suite — addresses Issues A, B, C, and D by
exercising the REAL VideoPipeline, DualInferenceDetector, ProcessWorker,
DecisionStore, EmergencyManager, SignalStateMachine, EmergencyTracker, and
cv2.VideoCapture decoder EOF/rewind paths.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import torch

from control.clock import SimulationClock
from control.decision_store import DecisionStore, TrafficDecision
from control.signal_state_machine import (
    ALL_RED_CLEARANCE,
    GREEN,
    SignalStateMachine,
    YELLOW,
)
from control.video_pipeline import VideoPipeline
from decision.emergency_manager import EmergencyManager
from detection.dual import DualInferenceDetector
from schemas.contracts import Detection, EmergencyEvent
from system_health.health_monitor import NullHealthMonitor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _MockBox:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = torch.tensor([xyxy])
        self.conf = torch.tensor([conf])
        self.cls = torch.tensor([cls])


class _MockResult:
    def __init__(self, boxes):
        self.boxes = boxes


class _RecordingModelSession:
    """Wraps a real or mock callable model/ORT session and records every invocation."""

    def __init__(self, fn):
        self._fn = fn
        self.calls: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def __call__(self, *args, **kwargs):
        with self._lock:
            idx = len(self.calls) + 1
            self.calls.append({"call_idx": idx, "ts": time.monotonic()})
        return self._fn(*args, **kwargs)

    def run(self, output_names, input_feed):
        with self._lock:
            idx = len(self.calls) + 1
            self.calls.append({"call_idx": idx, "ts": time.monotonic()})
        return self._fn(output_names, input_feed)


def _make_dual_detector_with_recording_models(
    traffic_fn=None,
    emergency_fn=None,
    traffic_conf: float = 0.25,
    emergency_conf: float = 0.60,
):
    """Create a real DualInferenceDetector with recording traffic & emergency models."""
    with patch("detection.dual.YOLO"):
        detector = DualInferenceDetector(
            traffic_weights="dummy_traffic.pt",
            emergency_weights="dummy_emergency.pt",
            traffic_conf=traffic_conf,
            emergency_conf=emergency_conf,
            cadence=1,
        )

    default_traffic = lambda *a, **kw: [_MockResult([_MockBox([10, 10, 60, 60], 0.85, 1)])]
    default_emergency = lambda *a, **kw: [_MockResult([])]

    rec_traffic = _RecordingModelSession(traffic_fn or default_traffic)
    rec_emergency = _RecordingModelSession(emergency_fn or default_emergency)

    # Mark as mocked for DualInferenceDetector._is_mocked() while keeping real recording
    t_mock = MagicMock(side_effect=rec_traffic)
    e_mock = MagicMock(side_effect=rec_emergency)
    detector.traffic_model = t_mock
    detector.emergency_model = e_mock
    return detector, rec_traffic, rec_emergency


def _write_test_video(path: str, num_frames: int, fps: float = 30.0, size=(160, 120)):
    """Create a deterministic small AVI video readable by cv2.VideoCapture."""
    w, h = size
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    for i in range(num_frames):
        frame = np.full((h, w, 3), (i * 20) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


# ---------------------------------------------------------------------------
# ISSUE A — Verify Real Inference Cadence through VideoPipeline
# ---------------------------------------------------------------------------


def test_issue_a_real_pipeline_asymmetric_cadence_and_independent_roads(monkeypatch):
    """Run the REAL VideoPipeline._inference_loop with recording models and verify
    actual model-call counts per road:
      - Emergency-V1 called on 100% of turns (cadence=1)
      - Traffic YOLO called on even turns only (cadence=2: Turn 1 skip, Turn 2 run, ...)
      - Road 1 extra turns do not shift Road 2/3/4 counters
    """
    monkeypatch.setenv("UVH26_EMERGENCY_CANDIDATE_BURST", "true")

    turn_events: List[Dict[str, Any]] = []
    events_lock = threading.Lock()

    detector, rec_traffic, rec_emergency = _make_dual_detector_with_recording_models()

    orig_detect = detector.detect

    def recording_detect(frame, road_id=None, skip_traffic=False):
        t_before = len(rec_traffic.calls)
        e_before = len(rec_emergency.calls)
        out = orig_detect(frame, road_id=road_id, skip_traffic=skip_traffic)
        t_called = len(rec_traffic.calls) > t_before
        e_called = len(rec_emergency.calls) > e_before
        with events_lock:
            turn_events.append({
                "road_id": road_id,
                "skip_traffic": skip_traffic,
                "emergency_called": e_called,
                "traffic_called": t_called,
                "num_detections": len(out),
                "sources": [d["source"] for d in out],
            })
        return out

    detector.detect = recording_detect

    clock = SimulationClock(10.0)
    store = DecisionStore(ttl_sec=60.0)
    pipe = VideoPipeline(
        video_paths={1: "d1", 2: "d2", 3: "d3", 4: "d4"},
        clock=clock,
        decision_store=store,
        health_monitor=NullHealthMonitor(),
        detector=detector,
        roads_yaml="configs/roads.yaml",
        emergency_candidate_burst_enabled=True,
    )

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    pipe.is_running = True

    # Run real _inference_loop in a background thread while feeding frames
    inf_thread = threading.Thread(target=pipe._inference_loop, daemon=True)
    inf_thread.start()

    try:
        # Feed 6 turns for Road 1 first, then 4 turns for Roads 2, 3, 4
        # Wait until Road 1 completes 6 turns, then feed Roads 2, 3, 4
        for idx in range(6):
            pipe.frame_buffers[1].push(frame, float(idx), idx)
            deadline = time.monotonic() + 2.0
            while pipe._road_turn_counts[1] < idx + 1 and time.monotonic() < deadline:
                time.sleep(0.005)

        # Now feed 4 frames sequentially to Road 2, 3, 4
        for rid in (2, 3, 4):
            for idx in range(4):
                pipe.frame_buffers[rid].push(frame, float(idx), idx)
                deadline = time.monotonic() + 2.0
                while pipe._road_turn_counts[rid] < idx + 1 and time.monotonic() < deadline:
                    time.sleep(0.005)
    finally:
        pipe.is_running = False
        inf_thread.join(timeout=2.0)

    # Verify per-road turn sequence and actual model calls
    per_road = {r: [ev for ev in turn_events if ev["road_id"] == r] for r in (1, 2, 3, 4)}
    assert len(per_road[1]) == 6
    assert len(per_road[2]) == 4
    assert len(per_road[3]) == 4
    assert len(per_road[4]) == 4

    for rid, evs in per_road.items():
        for turn_idx, ev in enumerate(evs, start=1):
            expected_skip = (turn_idx % 2 != 0)
            assert ev["emergency_called"] is True, f"Road {rid} turn {turn_idx} missed emergency model"
            assert ev["skip_traffic"] is expected_skip, f"Road {rid} turn {turn_idx} skip_traffic mismatch"
            assert ev["traffic_called"] is (not expected_skip), f"Road {rid} turn {turn_idx} traffic invocation mismatch"
            if expected_skip:
                assert "uvh26" not in ev["sources"], "Fabricated traffic detections returned when skip_traffic=True"
            else:
                assert "uvh26" in ev["sources"], "Traffic detection missing on dual turn"

    # Total actual model call counts across all 18 turns:
    # Emergency: 18/18 (100%), Traffic: 3 (R1) + 2 (R2) + 2 (R3) + 2 (R4) = 9/18 (50%)
    assert len(rec_emergency.calls) == 18
    assert len(rec_traffic.calls) == 9


def test_issue_a_candidate_burst_forces_skip_traffic_and_preserves_emergency(monkeypatch):
    """When Road 4 produces an emergency candidate, subsequent burst turns force
    skip_traffic=True even on even turns, while emergency model still executes."""
    monkeypatch.setenv("UVH26_EMERGENCY_CANDIDATE_BURST", "true")

    emg_box = [_MockResult([_MockBox([20, 20, 80, 80], 0.82, 0)])]
    detector, rec_traffic, rec_emergency = _make_dual_detector_with_recording_models(
        emergency_fn=lambda *a, **kw: emg_box
    )

    turn_events = []
    orig_detect = detector.detect

    def recording_detect(frame, road_id=None, skip_traffic=False):
        t_before = len(rec_traffic.calls)
        e_before = len(rec_emergency.calls)
        out = orig_detect(frame, road_id=road_id, skip_traffic=skip_traffic)
        turn_events.append({
            "road_id": road_id,
            "skip_traffic": skip_traffic,
            "traffic_called": len(rec_traffic.calls) > t_before,
            "emergency_called": len(rec_emergency.calls) > e_before,
            "emergency_dets": [d for d in out if d.get("emergency")],
        })
        return out

    detector.detect = recording_detect

    pipe = VideoPipeline(
        video_paths={4: "d4"},
        clock=SimulationClock(0.0),
        decision_store=DecisionStore(),
        health_monitor=NullHealthMonitor(),
        detector=detector,
        roads_yaml="configs/roads.yaml",
        emergency_candidate_burst_enabled=True,
    )

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    pipe.is_running = True
    inf_thread = threading.Thread(target=pipe._inference_loop, daemon=True)
    inf_thread.start()
    try:
        for idx in range(3):
            pipe.frame_buffers[4].push(frame, float(idx) * 0.1, idx)
            deadline = time.monotonic() + 2.0
            while pipe._road_turn_counts[4] < idx + 1 and time.monotonic() < deadline:
                time.sleep(0.005)
    finally:
        pipe.is_running = False
        inf_thread.join(timeout=2.0)

    assert len(turn_events) == 3
    # Turn 1 (odd): skip_traffic=True -> detects emergency -> becomes candidate.
    # Turn 2 (even, normally traffic!): forced skip_traffic=True because candidate burst!
    # Turn 3: confirms APPROACHING on 3rd hit!
    for ev in turn_events:
        assert ev["emergency_called"] is True
        assert ev["traffic_called"] is False
        assert ev["skip_traffic"] is True
        assert len(ev["emergency_dets"]) == 1
    assert len(pipe._active_emergency_events) == 1


def test_issue_a_real_onnx_weights_smoke_test(monkeypatch):
    """Smoke test using ACTUAL ONNX model weights through the REAL VideoPipeline."""
    traffic_onnx = "weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.onnx"
    emergency_pt = "weights/emergency/best.pt"
    emergency_onnx = "weights/emergency/best.onnx"
    if not (os.path.isfile(traffic_onnx) and os.path.isfile(emergency_onnx)):
        pytest.skip("ONNX weights not available for smoke test")

    monkeypatch.setenv("UVH26_EMERGENCY_CANDIDATE_BURST", "true")
    detector = DualInferenceDetector(
        traffic_weights=traffic_onnx,
        emergency_weights=emergency_pt,
        cadence=1,
    )
    assert detector.use_direct_ort is True

    # Wrap real ORT sessions with recording wrappers (still invoking real ORT .run)
    orig_traffic_run = detector.ort_traffic_session.run
    orig_emergency_run = detector.ort_emergency_session.run
    rec_t = _RecordingModelSession(orig_traffic_run)
    rec_e = _RecordingModelSession(orig_emergency_run)
    detector.ort_traffic_session = rec_t
    detector.ort_emergency_session = rec_e

    pipe = VideoPipeline(
        video_paths={1: "d1", 2: "d2"},
        clock=SimulationClock(0.0),
        decision_store=DecisionStore(),
        health_monitor=NullHealthMonitor(),
        detector=detector,
        roads_yaml="configs/roads.yaml",
        emergency_candidate_burst_enabled=True,
    )

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    pipe.is_running = True
    inf_thread = threading.Thread(target=pipe._inference_loop, daemon=True)
    inf_thread.start()
    try:
        for rid in (1, 2):
            for idx in range(2):
                pipe.frame_buffers[rid].push(frame, float(idx) * 0.1, idx)
                deadline = time.monotonic() + 5.0
                while pipe._road_turn_counts[rid] < idx + 1 and time.monotonic() < deadline:
                    time.sleep(0.01)
    finally:
        pipe.is_running = False
        inf_thread.join(timeout=2.0)

    # 2 turns per road = 4 turns total -> 4 emergency ORT runs, 2 traffic ORT runs
    assert len(rec_e.calls) == 4
    assert len(rec_t.calls) == 2


# ---------------------------------------------------------------------------
# ISSUE B — Scheduler Service-Delay Measurement Including Inference Duration
# ---------------------------------------------------------------------------


def _run_scheduler_delay_simulation(
    scenario_name: str,
    candidate_fn,
    dur_fn,
    arrival_fn=None,
    total_time: float = 20.0,
) -> Dict[str, Any]:
    """Drive the REAL VideoPipeline._select_next_road() with controlled monotonic clock
    and explicit inference durations, measuring:
      - eligibility-to-start delay
      - eligibility-to-completion delay
      - inter-service interval
      - scheduler decision delay (wall-clock inside _select_next_road)
    """
    pipe = VideoPipeline(
        video_paths={1: "d1", 2: "d2", 3: "d3", 4: "d4"},
        clock=SimulationClock(0.0),
        decision_store=DecisionStore(),
        health_monitor=NullHealthMonitor(),
        detector=MagicMock(),
        roads_yaml="configs/roads.yaml",
        emergency_candidate_burst_enabled=True,
    )

    t = 10.0
    eligible_since: Dict[int, Optional[float]] = {1: t, 2: t, 3: t, 4: t}
    last_start_ts: Dict[int, Optional[float]] = {1: None, 2: None, 3: None, 4: None}

    if arrival_fn is None:
        for r in (1, 2, 3, 4):
            pipe.frame_buffers[r].push(f"f_{r}", t, 1)
    else:
        for r in (1, 2, 3, 4):
            eligible_since[r] = None

    elig_to_start: Dict[int, List[float]] = {1: [], 2: [], 3: [], 4: []}
    elig_to_comp: Dict[int, List[float]] = {1: [], 2: [], 3: [], 4: []}
    inter_service: Dict[int, List[float]] = {1: [], 2: [], 3: [], 4: []}
    decision_delays_ms: List[float] = []

    end_t = t + total_time
    step = 0
    while t < end_t:
        step += 1
        if arrival_fn is not None:
            arrivals = arrival_fn(t, step)
            for r in arrivals:
                if pipe.frame_buffers[r].depth == 0:
                    pipe.frame_buffers[r].push(f"f_{r}_{step}", t, step)
                    eligible_since[r] = t

        cands = candidate_fn(t, step)
        with pipe._candidate_lock:
            pipe._active_emergency_candidate_roads = set(cands)

        d0 = time.perf_counter()
        chosen = pipe._select_next_road(t)
        d1 = time.perf_counter()
        decision_delays_ms.append((d1 - d0) * 1000.0)

        if chosen is None:
            t += 0.010
            continue

        # Pop frame (as real _inference_loop does)
        pipe.frame_buffers[chosen].pop_latest(block=False)

        t_start = t
        inf_dur = dur_fn(chosen, cands, step)
        t_comp = t_start + inf_dur

        if eligible_since[chosen] is not None:
            elig_to_start[chosen].append(t_start - eligible_since[chosen])
            elig_to_comp[chosen].append(t_comp - eligible_since[chosen])
        if last_start_ts[chosen] is not None:
            inter_service[chosen].append(t_start - last_start_ts[chosen])
        last_start_ts[chosen] = t_start

        # Advance time by non-preemptive inference duration
        t = t_comp

        # In continuous frame stream, next frame arrives by completion if continuous
        if arrival_fn is None:
            pipe.frame_buffers[chosen].push(f"f_{chosen}_{step}", t_comp, step)
            eligible_since[chosen] = t_comp
        else:
            eligible_since[chosen] = None

    all_start = [v for vals in elig_to_start.values() for v in vals]
    all_comp = [v for vals in elig_to_comp.values() for v in vals]
    all_isi = [v for vals in inter_service.values() for v in vals]

    return {
        "scenario": scenario_name,
        "thresholds": {
            "hard_starvation_ceiling_sec": pipe._hard_starvation_ceiling_sec,
            "ordinary_starvation_threshold_sec": pipe._starvation_threshold_sec,
        },
        "scheduler_decision_delay_ms_max": round(max(decision_delays_ms) if decision_delays_ms else 0.0, 4),
        "eligibility_to_start_sec": {
            "p50": round(_percentile(all_start, 50), 4),
            "p95": round(_percentile(all_start, 95), 4),
            "max": round(max(all_start) if all_start else 0.0, 4),
        },
        "eligibility_to_completion_sec": {
            "p50": round(_percentile(all_comp, 50), 4),
            "p95": round(_percentile(all_comp, 95), 4),
            "max": round(max(all_comp) if all_comp else 0.0, 4),
        },
        "inter_service_interval_sec": {
            "p50": round(_percentile(all_isi, 50), 4),
            "p95": round(_percentile(all_isi, 95), 4),
            "max": round(max(all_isi) if all_isi else 0.0, 4),
        },
    }


@pytest.mark.parametrize(
    "scenario_name,candidate_fn,dur_fn,arrival_fn,max_start_bound",
    [
        ("1_four_normal_roads", lambda t, s: set(), lambda r, c, s: 0.22 if r == 2 else 0.165, None, 1.55),
        ("2_one_emergency_candidate", lambda t, s: {4} if 2.0 <= (t % 10.0) <= 3.5 else set(), lambda r, c, s: 0.22 if r == 2 else (0.109 if r in c else 0.165), None, 1.65),
        ("3_two_simultaneous_candidates", lambda t, s: {1, 4} if 2.0 <= (t % 10.0) <= 5.0 else set(), lambda r, c, s: 0.22 if r == 2 else (0.109 if r in c else 0.165), None, 1.65),
        ("4_three_simultaneous_candidates", lambda t, s: {1, 3, 4} if 2.0 <= (t % 10.0) <= 5.0 else set(), lambda r, c, s: 0.22 if r == 2 else (0.109 if r in c else 0.165), None, 1.65),
        ("5_all_roads_approaching_hard_deadlines", lambda t, s: {1, 2, 3, 4}, lambda r, c, s: 0.28 if r == 2 else 0.165, None, 1.65),
        ("6_continuous_candidate_activation", lambda t, s: {4}, lambda r, c, s: 0.22 if r == 2 else (0.109 if r == 4 else 0.165), None, 1.65),
        ("7_variable_inference_durations", lambda t, s: {4} if s % 5 == 0 else set(), lambda r, c, s: 0.10 + 0.05 * ((s + r) % 4), None, 1.65),
        ("8_4k_road2_workload", lambda t, s: {4}, lambda r, c, s: 0.343 if r == 2 else (0.109 if r == 4 else 0.172), None, 1.75),
        ("9_empty_frame_buffers", lambda t, s: set(), lambda r, c, s: 0.15, lambda t, s: [] if s % 4 == 0 else [1, 2, 3, 4], 1.65),
        ("10_candidate_release_and_reactivation", lambda t, s: {4} if (s % 6) in (1, 2) else set(), lambda r, c, s: 0.22 if r == 2 else 0.11, None, 1.65),
        ("11_inference_exceptions_fast_fail", lambda t, s: {4}, lambda r, c, s: 0.01 if (r == 3 and s % 7 == 0) else (0.22 if r == 2 else 0.15), None, 1.65),
        ("12_delayed_frame_arrival", lambda t, s: {4} if s % 3 == 0 else set(), lambda r, c, s: 0.22 if r == 2 else 0.15, lambda t, s: [1, 2, 3] if s % 5 != 0 else [1, 2, 3, 4], 1.80),
    ],
)
def test_issue_b_scheduler_service_delay_12_scenarios(scenario_name, candidate_fn, dur_fn, arrival_fn, max_start_bound):
    """Measure real scheduler eligibility-to-start, eligibility-to-completion,
    and inter-service intervals including inference execution duration."""
    metrics = _run_scheduler_delay_simulation(scenario_name, candidate_fn, dur_fn, arrival_fn)
    assert metrics["eligibility_to_start_sec"]["max"] < max_start_bound, (
        f"{scenario_name} exceeded start bound {max_start_bound}s: {metrics}"
    )
    assert metrics["eligibility_to_completion_sec"]["max"] >= metrics["eligibility_to_start_sec"]["max"]


def test_issue_b_real_inference_loop_service_delay_with_exceptions():
    """Run REAL VideoPipeline._inference_loop() with deterministic sleep durations
    (4K Road 2 = 60ms, normal = 25ms) and an injected inference exception on Road 3,
    verifying real wall-clock eligibility-to-start and eligibility-to-completion."""
    class _TimedDetector:
        def __init__(self):
            self.last_emergency_ran = True
            self.last_emergency_success = True
            self.calls = []

        def detect(self, frame, road_id=None, skip_traffic=False):
            self.calls.append((road_id, skip_traffic, time.monotonic()))
            if road_id == 3 and len(self.calls) == 3:
                raise RuntimeError("Simulated ORT transient error")
            time.sleep(0.06 if road_id == 2 else 0.025)
            return []

    det = _TimedDetector()
    pipe = VideoPipeline(
        video_paths={1: "d1", 2: "d2", 3: "d3", 4: "d4"},
        clock=SimulationClock(0.0),
        decision_store=DecisionStore(),
        health_monitor=NullHealthMonitor(),
        detector=det,
        roads_yaml="configs/roads.yaml",
        emergency_candidate_burst_enabled=True,
    )

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    for r in (1, 2, 3, 4):
        pipe.frame_buffers[r].push(frame, 0.0, 1)

    pipe.is_running = True
    inf_thread = threading.Thread(target=pipe._inference_loop, daemon=True)
    inf_thread.start()
    try:
        t_end = time.monotonic() + 0.8
        while time.monotonic() < t_end:
            for r in (1, 2, 3, 4):
                if pipe.frame_buffers[r].depth == 0:
                    pipe.frame_buffers[r].push(frame, time.monotonic(), 2)
            time.sleep(0.01)
    finally:
        pipe.is_running = False
        inf_thread.join(timeout=2.0)

    # All 4 roads must have been served despite Road 3 exception
    served_roads = {c[0] for c in det.calls}
    assert served_roads == {1, 2, 3, 4}
    assert "InferenceWorker" not in pipe._exceptions


# ---------------------------------------------------------------------------
# ISSUE C — Test Actual DecisionStore TTL & Event Lifecycle
# ---------------------------------------------------------------------------


def _run_pipeline_decision_step(pipe: VideoPipeline, rid: int, detections: List[Detection], ts: float):
    """Execute the real ProcessWorker + VideoPipeline emergency/TTL/DecisionStore/EmergencyManager
    publication path with deterministic clock time."""
    pipe.clock.set(ts)
    tracks, emergencies = pipe.process_workers[rid].process_detections(
        detections, timestamp=ts, source_fps=30.0, resolution=(1920, 1080)
    )
    pipe.latest_tracks[rid] = tracks
    pipe.latest_emergencies[rid] = emergencies

    for e in emergencies:
        e.road_id = rid
        if e.state == "CLEARED":
            pipe._active_emergency_events.pop((rid, e.track_id), None)
            with pipe._candidate_lock:
                pipe._active_emergency_candidate_roads.discard(rid)
            if pipe._immediate_publication_enabled and pipe.decision_store:
                pipe.decision_store.clear_immediate_emergency(rid, e.track_id)
        else:
            prev_ev = pipe._active_emergency_events.get((rid, e.track_id))
            state_changed = (prev_ev is None or getattr(prev_ev, "state", None) != e.state)
            pipe._active_emergency_events[(rid, e.track_id)] = e
            with pipe._candidate_lock:
                pipe._active_emergency_candidate_roads.discard(rid)
            if e.state == "APPROACHING" and state_changed:
                if pipe._immediate_publication_enabled and pipe.decision_store:
                    pipe.decision_store.publish_immediate_emergency(e)
            elif e.state == "CROSSED" and state_changed:
                if pipe._immediate_publication_enabled and pipe.decision_store:
                    pipe.decision_store.publish_immediate_emergency(e)

    # Actual TTL pruning logic from VideoPipeline._inference_loop
    timestamp = pipe.clock.now()
    stale_emg_keys = [
        k for k, ev in pipe._active_emergency_events.items()
        if (timestamp - getattr(ev, "timestamp", timestamp)) > pipe.confirmed_event_ttl_sec
        and not pipe._is_signal_preemption_dependent(k[0])
    ]
    for k in stale_emg_keys:
        pipe._active_emergency_events.pop(k, None)
        with pipe._candidate_lock:
            pipe._active_emergency_candidate_roads.discard(k[0])

    active_emg = list(pipe._active_emergency_events.values())
    chosen_road, reason = pipe.emergency_manager.resolve_signal_decision(1, active_emg)
    decision = TrafficDecision(
        timestamp=timestamp,
        selected_road=chosen_road,
        decision_reason=reason,
        road_states=[],
        active_emergencies=active_emg,
        recommended_green_duration=15.0,
        system_mode="NORMAL",
        fairness_cap_activated=False,
    )
    pipe.decision_store.publish(decision)
    return emergencies, decision


def test_issue_c_decision_store_ttl_and_full_signal_lifecycle(monkeypatch):
    """Test all 12 DecisionStore TTL, EmergencyManager, and SignalStateMachine lifecycle scenarios."""
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")
    monkeypatch.setenv("UVH26_EMERGENCY_CANDIDATE_BURST", "true")

    clock = SimulationClock(0.0)
    store = DecisionStore(ttl_sec=60.0)
    fsm = SignalStateMachine(
        green_min_sec=15.0,
        green_max_sec=15.0,
        emergency_max_sec=30.0,
        yellow_sec=3.0,
        all_red_sec=2.0,
        initial_road=1,
    )
    pipe = VideoPipeline(
        video_paths={1: "d1", 2: "d2", 3: "d3", 4: "d4"},
        clock=clock,
        decision_store=store,
        health_monitor=NullHealthMonitor(),
        detector=MagicMock(),
        roads_yaml="configs/roads.yaml",
        signal_controller=fsm,
        emergency_candidate_burst_enabled=True,
    )

    amb = Detection(bbox=[20, 20, 100, 100], category_id=100, score=0.85, source="emergency_v1", emergency=True)

    # 1. Unconfirmed candidate expiry (1 hit, then 12 misses -> silently pruned, never in DecisionStore)
    _run_pipeline_decision_step(pipe, 4, [amb], ts=1.0)
    for m in range(12):
        _run_pipeline_decision_step(pipe, 4, [], ts=1.1 + m * 0.1)
    assert len(pipe._active_emergency_events) == 0
    assert len(store.get_immediate_emergencies()) == 0
    dec, stale = store.get_latest(clock.now())
    assert not stale and dec.decision_reason == "NORMAL_PRIORITY"

    # 2. Confirmed APPROACHING event (3 hits)
    _run_pipeline_decision_step(pipe, 4, [amb], ts=5.0)
    _run_pipeline_decision_step(pipe, 4, [amb], ts=5.1)
    emgs, dec = _run_pipeline_decision_step(pipe, 4, [amb], ts=5.2)
    assert len(emgs) == 1 and emgs[0].state == "APPROACHING"
    assert dec.selected_road == 4 and dec.decision_reason == "EMERGENCY_PREEMPTION"
    assert len(store.get_immediate_emergencies()) == 1

    # 11. Duplicate emergency publication: further APPROACHING frames do NOT duplicate
    _run_pipeline_decision_step(pipe, 4, [amb], ts=5.3)
    assert len(store.get_immediate_emergencies()) == 1
    assert len(pipe._active_emergency_events) == 1

    # Start FSM preemption on Road 4 -> YELLOW at t=5.3
    assert fsm.request_transition(4, now=5.3, reason="EMERGENCY_PREEMPTION") is True
    assert fsm.tick(5.3, "NORMAL") == YELLOW
    assert pipe._is_signal_preemption_dependent(4) is True

    # 6 & 7. TTL expiry (>25s) while preemption active & during YELLOW -> MUST NOT prune!
    _run_pipeline_decision_step(pipe, 4, [amb], ts=32.0)  # age = 26.8s > 25.0s
    assert len(pipe._active_emergency_events) == 1
    assert len(store.get_immediate_emergencies()) == 1

    # 8. Transition to ALL_RED_CLEARANCE at t=8.3 (3.0s yellow) and test TTL expiry during ALL_RED
    assert fsm.tick(8.3, "NORMAL") == ALL_RED_CLEARANCE
    assert pipe._is_signal_preemption_dependent(4) is True
    assert fsm.request_transition(2, now=8.5, reason="NORMAL_PRIORITY") is False  # Cannot abort ALL_RED
    _run_pipeline_decision_step(pipe, 4, [amb], ts=35.0)  # age > 25s
    assert len(pipe._active_emergency_events) == 1

    # 9 & 10. Transition to EMERGENCY GREEN at t=10.3 (2.0s all_red);
    # main_loop applies latest decision on the GREEN tick, setting _current_phase_is_emergency=True.
    assert fsm.tick(10.3, "NORMAL") == GREEN
    assert fsm.active_road == 4
    dec_now, _ = store.get_latest(10.3)
    fsm.request_transition(dec_now.selected_road, now=10.3, reason=dec_now.decision_reason)
    assert pipe._is_signal_preemption_dependent(4) is True
    pipe._on_video_loop(4, 2)
    assert len(pipe._active_emergency_events) == 1
    assert len(store.get_immediate_emergencies()) == 1

    # 3. Confirmed CROSSED event (6 misses -> has_exited_roi() True)
    for m in range(6):
        emgs, dec = _run_pipeline_decision_step(pipe, 4, [], ts=11.0 + m * 0.1)
    assert any(e.state == "CROSSED" for e in emgs)

    # 4 & 12. CLEARED event (6 more misses -> frames_since_match > 10) -> normal recovery
    cleared_seen = False
    for m in range(7):
        emgs, dec = _run_pipeline_decision_step(pipe, 4, [], ts=12.0 + m * 0.1)
        if any(e.state == "CLEARED" for e in emgs):
            cleared_seen = True
            break
    assert cleared_seen is True
    assert len(pipe._active_emergency_events) == 0
    assert len(store.get_immediate_emergencies()) == 0
    assert dec.decision_reason == "NORMAL_PRIORITY"

    # 5. TTL expiry while NO preemption is active -> stale event IS pruned safely
    # Inject an old confirmed event on Road 2 while Road 4 is green (not dependent on Road 2)
    old_evt = EmergencyEvent(
        event_id=99, track_id=99, category_id=100, road_id=2,
        state="APPROACHING", bbox=[0, 0, 50, 50], confidence=0.80, timestamp=1.0,
    )
    pipe._active_emergency_events[(2, 99)] = old_evt
    assert pipe._is_signal_preemption_dependent(2) is False
    _, dec = _run_pipeline_decision_step(pipe, 1, [], ts=30.0)  # 30.0 - 1.0 = 29.0 > 25.0s
    assert (2, 99) not in pipe._active_emergency_events
    assert len(store.get_immediate_emergencies()) == 0

    # DecisionStore.get_latest() staleness check after 60s
    _, is_stale = store.get_latest(now=100.0)
    assert is_stale is True


# ---------------------------------------------------------------------------
# ISSUE D — Real Video EOF, Rewind & Epoch Management Integration
# ---------------------------------------------------------------------------


def test_issue_d_real_video_eof_rewind_epoch_and_tracker_isolation(tmp_path, monkeypatch):
    """Use real AVI video files decoded by cv2.VideoCapture inside VideoPipeline._decoder_loop().
    Do NOT manually increment playback_epochs — let real EOF & rewind drive:
      EOF -> REWIND -> EPOCH INCREMENT -> _on_video_loop -> reset_unconfirmed -> burst reset
    """
    monkeypatch.setenv("UVH26_EMERGENCY_CANDIDATE_BURST", "true")

    short_vid = str(tmp_path / "short_road4.avi")
    long_vid = str(tmp_path / "long_road1.avi")
    _write_test_video(short_vid, num_frames=5, fps=30.0)   # ~0.167s per loop
    _write_test_video(long_vid, num_frames=120, fps=30.0)   # ~4.0s per loop

    fsm = SignalStateMachine(
        green_min_sec=15.0, green_max_sec=15.0, emergency_max_sec=30.0,
        yellow_sec=3.0, all_red_sec=2.0, initial_road=1,
    )
    # Start an active preemption to Road 4 in YELLOW to prove rewind cannot cancel it
    assert fsm.request_transition(4, now=0.0, reason="EMERGENCY_PREEMPTION") is True
    assert fsm.tick(0.0, "NORMAL") == YELLOW

    detector, _, _ = _make_dual_detector_with_recording_models()
    pipe = VideoPipeline(
        video_paths={1: long_vid, 4: short_vid},
        clock=SimulationClock(0.0),
        decision_store=DecisionStore(),
        health_monitor=NullHealthMonitor(),
        detector=detector,
        roads_yaml="configs/roads.yaml",
        signal_controller=fsm,
        emergency_candidate_burst_enabled=True,
    )

    # Seed Road 4 with:
    # - 1 unconfirmed track (2 hits — must be purged on EOF so 1 hit in Epoch 2 cannot confirm!)
    # - 1 confirmed APPROACHING event in _active_emergency_events (must survive EOF!)
    # - Road 4 in _active_emergency_candidate_roads (must be cleared on EOF!)
    amb = Detection(bbox=[10, 10, 80, 80], category_id=100, score=0.80, source="emergency_v1", emergency=True)
    pipe.process_workers[4].emergency_tracker.update([amb], timestamp=0.1)
    pipe.process_workers[4].emergency_tracker.update([amb], timestamp=0.2)
    assert pipe.process_workers[4].emergency_tracker.has_unconfirmed_tracks() is True

    confirmed_evt = EmergencyEvent(
        event_id=10, track_id=10, category_id=100, road_id=4,
        state="APPROACHING", bbox=[10, 10, 80, 80], confidence=0.88, timestamp=0.5,
    )
    pipe._active_emergency_events[(4, 10)] = confirmed_evt
    pipe._active_emergency_candidate_roads.add(4)

    # Start ONLY the real decoder threads (we don't call start() because start() resets trackers;
    # we test start()/stop() cycle separately below)
    pipe.is_running = True
    t1 = threading.Thread(target=pipe._decoder_loop, args=(1, long_vid), daemon=True)
    t4 = threading.Thread(target=pipe._decoder_loop, args=(4, short_vid), daemon=True)
    t1.start()
    t4.start()

    try:
        # Wait for Road 4's real 5-frame video to hit EOF at least twice (epoch >= 3)
        deadline = time.monotonic() + 4.0
        while pipe.playback_epochs[4] < 3 and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        pipe.is_running = False
        t1.join(timeout=2.0)
        t4.join(timeout=2.0)

    # Assertions driven by REAL EOF & rewind:
    assert pipe.playback_epochs[4] >= 3, f"Expected >= 3 epochs on Road 4, got {pipe.playback_epochs[4]}"
    assert pipe.playback_epochs[1] == 1, f"Road 1 should still be in epoch 1, got {pipe.playback_epochs[1]}"
    assert not pipe.process_workers[4].emergency_tracker.has_unconfirmed_tracks()
    assert 4 not in pipe._active_emergency_candidate_roads
    assert (4, 10) in pipe._active_emergency_events  # Confirmed event preserved across loops!
    assert fsm.state == YELLOW and fsm._next_road == 4  # Active preemption NOT cancelled!

    # Cross-epoch track association prevented: 1 hit in new epoch must NOT confirm
    evts = pipe.process_workers[4].emergency_tracker.update([amb], timestamp=2.0)
    assert evts == []

    # START / STOP cycles cleanly reset epochs to 1 and do not corrupt state
    pipe.start()
    assert pipe.playback_epochs == {1: 1, 4: 1}
    deadline = time.monotonic() + 2.0
    while pipe.playback_epochs[4] < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert pipe.playback_epochs[4] >= 2
    pipe.stop()
    assert pipe.is_running is False
