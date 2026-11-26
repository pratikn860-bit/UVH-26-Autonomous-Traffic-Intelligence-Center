"""
tests/test_step11_dashboard_startup.py
======================================
Deterministic regression suite for Step 11 dashboard runtime lifecycle,
START/STOP idempotency, MJPEG frame decoding, SSE/telemetry, and safe timestamps.

Uses a controlled mock runtime (no real ONNX inference or long video decoding).
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import dashboard.api as api
import dashboard.server as server
from control.clock import SimulationClock
from control.decision_store import DecisionStore, TrafficDecision
from control.signal_state_machine import SignalStateMachine
from schemas.contracts import RoadState
from system_health.health_monitor import HealthMonitor


class _FakePipeline:
    """Controlled four-road pipeline stub for deterministic Step 11 tests."""

    def __init__(self, video_paths=None):
        self.video_paths = dict(
            video_paths
            or {
                1: "uploads/road1.mp4",
                2: "uploads/road2.mp4",
                3: "uploads/road3.mp4",
                4: "uploads/road4.mp4",
            }
        )
        self.is_running = False
        self.start_calls = 0
        self.stop_calls = 0
        self.display_frames = {}
        self.display_seq = {rid: 0 for rid in self.video_paths}
        self.latest_tracks = {rid: [] for rid in self.video_paths}
        self.latest_emergencies = {rid: [] for rid in self.video_paths}
        self.source_resolutions = {rid: (640, 360) for rid in self.video_paths}
        self.source_fps = {1: 25.0, 2: 50.0, 3: 29.94, 4: 60.0}
        self.ai_fps_rates = {rid: 0.0 for rid in self.video_paths}
        self.latency_stats = {}
        self.emergency_history = []
        self._decoder_threads = []

    def start(self):
        if self.is_running:
            return
        self.start_calls += 1
        self.is_running = True
        for rid in self.video_paths:
            img = np.full((360, 640, 3), 40 * rid, dtype=np.uint8)
            cv2.putText(img, f"LIVE R{rid}", (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            self.display_frames[rid] = img
            self.display_seq[rid] += 1
            self.ai_fps_rates[rid] = 12.5
            self.latest_tracks[rid] = [
                SimpleNamespace(track_id=rid, bbox=[50.0, 60.0, 180.0, 160.0], category_id=2, confidence=0.9)
            ]

    def stop(self):
        if not self.is_running:
            return
        self.stop_calls += 1
        self.is_running = False
        self.display_frames.clear()
        for rid in self.display_seq:
            self.display_seq[rid] = 0
        for rid in self.ai_fps_rates:
            self.ai_fps_rates[rid] = 0.0


class _ControlledRuntime:
    """Deterministic replacement for DashboardRuntime during unit tests."""

    def __init__(self, fail_on_start: bool = False):
        self.fail_on_start = fail_on_start
        self.clock = SimulationClock(1000.0)
        self.health = HealthMonitor()
        self.store = DecisionStore(ttl_sec=60.0)
        self.fsm = SignalStateMachine(15.0, 15.0, 30.0, 3.0, 2.0, initial_road=1)
        self.pipeline: _FakePipeline | None = None
        self.created_pipelines = 0
        self.lock = threading.RLock()

    def install(self):
        api.set_application_mode("PROTOTYPE")
        api.inject_dependencies(self.clock, self.health, self.store, self.fsm, None)
        api.register_runtime_controller(self.start, self.stop)
        api.set_runtime_status("STOPPED", None)

    def start(self):
        with self.lock:
            if self.fail_on_start:
                raise RuntimeError("Simulated model initialization failure")
            if self.pipeline is not None and self.pipeline.is_running:
                api.set_runtime_status("RUNNING", None)
                return {
                    "status": "already_running",
                    "runtime_status": "RUNNING",
                    "application_mode": "PROTOTYPE",
                    "running": True,
                    "sources": {r: api._active_sources[r]["filename"] for r in api._active_sources},
                }
            if self.pipeline is None:
                self.pipeline = _FakePipeline({r: api._active_sources[r]["path"] for r in (1, 2, 3, 4)})
                self.created_pipelines += 1
            api.inject_dependencies(self.clock, self.health, self.store, self.fsm, self.pipeline)
            self.pipeline.start()
            self.store.publish(
                TrafficDecision(
                    timestamp=self.clock.now(),
                    selected_road=1,
                    decision_reason="NORMAL_PRIORITY",
                    road_states=[
                        RoadState(road_id=r, count=r * 2, pce_load=float(r * 2), density=0.1, queue_length=1, avg_waiting_time=2.0, velocity_avg=10.0, congestion_level=0.1, road_load_score=0.2)
                        for r in (1, 2, 3, 4)
                    ],
                    active_emergencies=[],
                    recommended_green_duration=15.0,
                    system_mode="NORMAL",
                )
            )
            api.set_runtime_status("RUNNING", None)
            return {
                "status": "started",
                "runtime_status": "RUNNING",
                "application_mode": "PROTOTYPE",
                "running": True,
                "sources": {r: api._active_sources[r]["filename"] for r in api._active_sources},
            }

    def stop(self):
        with self.lock:
            if self.pipeline is not None and self.pipeline.is_running:
                self.pipeline.stop()
            self.store.clear()
            api.set_runtime_status("STOPPED", None)
            return {
                "status": "stopped",
                "runtime_status": "STOPPED",
                "application_mode": "PROTOTYPE",
                "running": False,
            }


@pytest.fixture
def controlled_runtime():
    rt = _ControlledRuntime()
    rt.install()
    yield rt
    api.register_runtime_controller(None, None)
    api.inject_dependencies(None, None, None, None, None)
    api.set_runtime_status("STOPPED", None)


def test_6_1_app_startup_idle_not_undefined_and_does_not_auto_start():
    """6.1: server:app lifespan starts STOPPED in valid mode without auto-starting inference."""
    server.runtime_manager.stop()
    server.runtime_manager.pipeline = None
    api.inject_dependencies(None, None, None, None, None)
    try:
        with TestClient(server.app) as client:
            resp = client.get("/api/state")
            assert resp.status_code == 200
            data = resp.json()
            assert data["application_mode"] in ("PROTOTYPE", "DEMO")
            assert data["application_mode"] != "UNDEFINED"
            assert data["system_mode"] != "UNDEFINED"
            assert data["runtime_status"] == "STOPPED"
            assert data["verified_streams"] == 0
            assert data["telemetry"]["health"]["signal_fsm"] == "STANDBY"
            assert server.runtime_manager.pipeline is None
    finally:
        api.register_runtime_controller(None, None)
        api.inject_dependencies(None, None, None, None, None)
        api.set_runtime_status("STOPPED", None)


def test_6_2_start_stop_idempotent_restart_and_error_handling(controlled_runtime):
    """6.2: START/STOP idempotency, 4-road pipeline activation, restart, and error handling."""
    client = TestClient(api.app)

    r1 = client.post("/api/start")
    assert r1.status_code == 200
    assert r1.json()["status"] == "started"
    assert r1.json()["running"] is True
    assert set(controlled_runtime.pipeline.video_paths.keys()) == {1, 2, 3, 4}
    assert controlled_runtime.pipeline.start_calls == 1

    # Repeated START is idempotent (no duplicate pipelines/workers)
    r2 = client.post("/api/start")
    assert r2.status_code == 200
    assert r2.json()["status"] == "already_running"
    assert controlled_runtime.created_pipelines == 1
    assert controlled_runtime.pipeline.start_calls == 1

    # STOP stops cleanly and repeated STOP is safe
    s1 = client.post("/api/stop")
    assert s1.status_code == 200
    assert s1.json()["running"] is False
    assert s1.json()["runtime_status"] == "STOPPED"
    s2 = client.post("/api/stop")
    assert s2.status_code == 200
    assert s2.json()["running"] is False

    # START after STOP restarts cleanly without creating duplicate workers
    r3 = client.post("/api/start")
    assert r3.status_code == 200
    assert r3.json()["running"] is True
    assert controlled_runtime.created_pipelines == 1
    assert controlled_runtime.pipeline.start_calls == 2

    # Error path returns meaningful error JSON and ERROR status
    controlled_runtime.stop()
    controlled_runtime.fail_on_start = True
    err = client.post("/api/start")
    assert err.status_code == 500
    assert err.json()["runtime_status"] == "ERROR"
    assert "Simulated model initialization failure" in err.json()["detail"]


def _extract_first_mjpeg_frame(raw_bytes: bytes) -> np.ndarray | None:
    soi = raw_bytes.find(b"\xff\xd8")
    eoi = raw_bytes.find(b"\xff\xd9", soi + 2 if soi >= 0 else 0)
    if soi < 0 or eoi < 0:
        return None
    jpg = raw_bytes[soi : eoi + 2]
    arr = np.frombuffer(jpg, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def test_6_3_camera_endpoints_decode_valid_jpegs_idle_and_live(controlled_runtime):
    """6.3: /api/video/{1..4} stream decodable JPEGs in both idle and active states."""
    async def _read_chunk(road_id: int) -> bytes:
        from starlette.requests import Request

        async def _recv():
            return {"type": "http.request", "body": b"", "more_body": False}

        scope = {
            "type": "http",
            "method": "GET",
            "path": f"/api/video/{road_id}",
            "headers": [],
        }
        req = Request(scope, receive=_recv)
        resp = await api.video_feed_road(road_id, req)
        gen = resp.body_iterator
        chunk = await gen.__anext__()
        await gen.aclose()
        return chunk if isinstance(chunk, bytes) else chunk.encode()

    # Idle placeholder JPEG decodes cleanly
    idle_chunk = asyncio.run(_read_chunk(1))
    idle_img = _extract_first_mjpeg_frame(idle_chunk)
    assert idle_img is not None and idle_img.shape[:2] == (360, 640)

    # Start controlled pipeline and verify all 4 live annotated JPEG frames decode cleanly
    client = TestClient(api.app)
    assert client.post("/api/start").json()["running"] is True

    for rid in (1, 2, 3, 4):
        live_chunk = asyncio.run(_read_chunk(rid))
        live_img = _extract_first_mjpeg_frame(live_chunk)
        assert live_img is not None
        assert live_img.shape[:2] == (360, 640)
        assert float(live_img.mean()) > 0.0  # non-black annotated frame

    # Invalid road id rejected cleanly
    assert client.get("/api/video/99").status_code == 404


def test_6_4_telemetry_sse_status_changes_and_safe_timestamps(controlled_runtime):
    """6.4: State/SSE telemetry reflects STOPPED->RUNNING->STOPPED, per-road stats, and valid timestamps."""
    client = TestClient(api.app)

    idle_state = client.get("/api/state").json()
    assert idle_state["runtime_status"] == "STOPPED"
    assert idle_state["verified_streams"] == 0
    assert idle_state["telemetry"]["health"]["signal_fsm"] == "STANDBY"
    assert isinstance(idle_state["timestamp"], (int, float))

    client.post("/api/start")
    running_state = client.get("/api/state").json()
    assert running_state["runtime_status"] == "RUNNING"
    assert running_state["verified_streams"] == 4
    assert running_state["telemetry"]["health"]["signal_fsm"] == "RUNNING"
    assert running_state["telemetry"]["health"]["video_streams"] == "4/4 Connected"
    assert len(running_state["roads"]) == 4
    assert running_state["telemetry"]["fps"]["ai_inference_fps"] == {"1": 12.5, "2": 12.5, "3": 12.5, "4": 12.5}

    # Verify SSE generator yields valid JSON payload with expected Step 11 keys
    async def _one_sse():
        from starlette.requests import Request

        async def _recv():
            return {"type": "http.request", "body": b"", "more_body": False}

        req = Request({"type": "http", "method": "GET", "path": "/api/stream", "headers": []}, receive=_recv)
        resp = await api.state_stream(req)
        item = await resp.body_iterator.__anext__()
        await resp.body_iterator.aclose()
        return json.loads(item["data"])

    sse_payload = asyncio.run(_one_sse())
    assert sse_payload["runtime_status"] == "RUNNING"
    assert sse_payload["application_mode"] == "PROTOTYPE"
    assert sse_payload["verified_streams"] == 4

    client.post("/api/stop")
    stopped_state = client.get("/api/state").json()
    assert stopped_state["runtime_status"] == "STOPPED"
    assert stopped_state["verified_streams"] == 0
    assert stopped_state["telemetry"]["health"]["signal_fsm"] == "STANDBY"

    # Frontend safety: formatTimeSafe & state.error handling + HTTP/1.1 connection pool guards
    static_dir = os.path.join(os.path.dirname(__file__), "..", "dashboard", "static")
    with open(os.path.join(static_dir, "script.js"), "r", encoding="utf-8") as f:
        js = f.read()
    assert "formatTimeSafe" in js
    assert "state.error" in js
    assert "sseConnection.close()" in js
    assert "detachVideoStreams" in js
    assert "attachVideoStreams" in js

    with open(os.path.join(static_dir, "index.html"), "r", encoding="utf-8") as f:
        html = f.read()
    for rid in (1, 2, 3, 4):
        assert f'src="/api/video/{rid}"' not in html, f"index.html must not eagerly open /api/video/{rid} while STOPPED"
