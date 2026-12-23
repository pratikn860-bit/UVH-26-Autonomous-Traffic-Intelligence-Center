"""
tests/test_manual_upload_source_switching.py
=============================================
Deterministic regression tests for manual video upload protection and
four-road source switching (Reproduction of bug from 20261128-0432-48.3993525.mp4).

Verifies ACTUAL decoded frames, live MJPEG JPEG pixels, AI inference frames,
state/race protection, persistence across STOP->START cycles, isolation across
the other 3 roads, custom video failure handling (no silent fallback), and UI guards.
"""

import asyncio
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import dashboard.api as api
import dashboard.server as server_mod
from dashboard.auth import SESSION_COOKIE_NAME


def _make_solid_mp4(path: Path, bgr: tuple[int, int, int], width: int = 320, height: int = 240, fps: float = 15.0, frames: int = 45) -> Path:
    """Write a deterministic solid-color MP4 readable by OpenCV without external assets."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Failed to create test MP4 at {path}"
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = bgr
    # Stamp high-contrast center box so compressed codecs still preserve crisp pixels
    cv2.rectangle(frame, (20, 20), (width - 20, height - 20), bgr, -1)
    for _ in range(frames):
        writer.write(frame)
    writer.release()
    assert path.is_file() and path.stat().st_size > 0
    return path


def _extract_first_mjpeg_frame(raw_bytes: bytes) -> np.ndarray:
    soi = raw_bytes.find(b"\xff\xd8")
    eoi = raw_bytes.find(b"\xff\xd9", soi + 2 if soi >= 0 else 0)
    assert soi != -1 and eoi != -1, "No JPEG markers found in MJPEG chunk"
    arr = np.frombuffer(raw_bytes[soi : eoi + 2], dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert img is not None, "Failed to decode JPEG chunk"
    return img


def _mean_center_bgr(img: np.ndarray) -> tuple[float, float, float]:
    """Return mean BGR inside center region (avoids any edge overlays/borders)."""
    h, w = img.shape[:2]
    crop = img[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    b, g, r = crop.mean(axis=(0, 1))
    return float(b), float(g), float(r)


def _assert_matches_solid_bgr(img: np.ndarray, expected: tuple[int, int, int], label: str = "") -> None:
    b, g, r = _mean_center_bgr(img)
    eb, eg, er = expected
    tol = 45.0  # tolerant of MP4 + JPEG chroma subsampling, fatal to wrong video
    assert abs(b - eb) < tol and abs(g - eg) < tol and abs(r - er) < tol, (
        f"{label}: expected BGR near {expected}, got ({b:.1f}, {g:.1f}, {r:.1f})"
    )


async def _read_live_mjpeg_frame(client: TestClient, road_id: int, timeout_s: float = 5.0) -> np.ndarray:
    cookie_val = client.cookies.get(SESSION_COOKIE_NAME)
    assert cookie_val
    hdrs = [(b"cookie", f"{SESSION_COOKIE_NAME}={cookie_val}".encode("ascii"))]

    async def _recv():
        return {"type": "http.request", "body": b"", "more_body": False}

    req = Request(
        {"type": "http", "method": "GET", "path": f"/api/video/{road_id}", "headers": hdrs},
        receive=_recv,
    )
    resp = await api.video_feed_road(road_id, req)
    gen = resp.body_iterator
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            chunk = await asyncio.wait_for(gen.__anext__(), timeout=2.5)
            raw = chunk if isinstance(chunk, bytes) else chunk.encode()
            img = _extract_first_mjpeg_frame(raw)
            # Wait past black/dark placeholder frames until real decoded video frame arrives
            h, w = img.shape[:2]
            if (w, h) != (640, 360) or float(img.mean()) > 20.0:
                return img
        raise AssertionError(f"Timed out waiting for live non-placeholder MJPEG frame on Road {road_id}")
    finally:
        await gen.aclose()


class _SpyDetector:
    """Thread-safe mock detector recording exact BGR frames processed for AI inference."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.seen_frames: list[np.ndarray] = []
        self.seen_shapes: list[tuple[int, int]] = []

    def detect(self, frame, **kwargs):
        with self.lock:
            self.seen_frames.append(frame.copy())
            self.seen_shapes.append((int(frame.shape[1]), int(frame.shape[0])))
        time.sleep(0.002)
        return []


def _wait_until(predicate, timeout_s: float = 6.0, msg: str = "condition") -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for {msg}")


@pytest.fixture
def live_runtime_client(tmp_path, monkeypatch):
    """Set up authenticated DashboardRuntime in MOCK mode with full test cleanup."""
    monkeypatch.setenv("UVH_ADMIN_USER", "uvh_upload_admin")
    monkeypatch.setenv("UVH_ADMIN_PASSWORD", "Upload$ecretPass123!")
    monkeypatch.setenv("UVH_SESSION_SECRET", "upload-test-session-secret-0123456789abcdef")
    monkeypatch.delenv("UVH_DISABLE_AUTH", raising=False)
    monkeypatch.setenv("UVH_MODE", "MOCK")
    monkeypatch.setenv("UVH_APP_MODE", "PROTOTYPE")

    upload_dir = Path(api.CUSTOM_UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    pre_existing_uploads = {p.name for p in upload_dir.iterdir()}

    saved = (
        api._clock,
        api._health_monitor,
        api._decision_store,
        api._signal_controller,
        api._pipeline,
        api._runtime_start_fn,
        api._runtime_stop_fn,
        api._runtime_status,
        api._runtime_error,
        api._application_mode,
        api._runtime_transition_seq,
        api._stopped_epoch,
        dict({k: dict(v) for k, v in api._active_sources.items()}),
    )

    api._active_sources.clear()
    for k, v in api.DEFAULT_VIDEO_SOURCES.items():
        api._active_sources[k] = dict(v)
    api.inject_dependencies(None, None, None, None, None)
    api.register_runtime_controller(None, None)
    api.set_runtime_status("STOPPED", None)
    api.clear_jpeg_cache()

    rt = server_mod.DashboardRuntime()
    rt.db_path = str(tmp_path / "analytics.db")
    spy = _SpyDetector()
    rt._detector = spy
    rt._detector_mode = "MOCK"
    rt.initialize_idle()

    client = TestClient(api.app)
    login = client.post(
        "/api/auth/login",
        json={"username": "uvh_upload_admin", "password": "Upload$ecretPass123!"},
    )
    assert login.status_code == 200

    try:
        yield client, rt, spy
    finally:
        try:
            rt.shutdown()
        except Exception:
            pass
        api.register_runtime_controller(None, None)
        api._active_sources.clear()
        for k, v in saved[12].items():
            api._active_sources[k] = dict(v)
        (
            api._clock,
            api._health_monitor,
            api._decision_store,
            api._signal_controller,
            api._pipeline,
            api._runtime_start_fn,
            api._runtime_stop_fn,
            api._runtime_status,
            api._runtime_error,
            api._application_mode,
            api._runtime_transition_seq,
            api._stopped_epoch,
        ) = saved[:12]
        api.clear_jpeg_cache()
        for p in upload_dir.iterdir():
            if p.name not in pre_existing_uploads and p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass


def test_01_reset_then_upload_synchronizes_decoder_mjpeg_and_ai(live_runtime_client, tmp_path):
    """
    Reproduce exact 20261128-0432-48.3993525.mp4 root cause:
    RESET ALL -> UPLOAD custom Road 4 video -> START ANALYSIS.
    Pipeline decoder, /api/video/4 MJPEG stream, and AI detector MUST receive
    the actual custom SOLID-MAGENTA frames (NOT default uploads/road4.mp4).
    """
    client, rt, spy = live_runtime_client
    magenta = (255, 0, 255)
    custom_vid = _make_solid_mp4(tmp_path / "road4_custom_magenta.mp4", magenta, width=320, height=240)

    # Prior bug: /api/reset_sources rebound api._active_sources while server held stale dict ref
    reset_resp = client.post("/api/reset_sources")
    assert reset_resp.status_code == 200

    epoch = api.get_runtime_stopped_epoch()
    assert epoch >= 1
    with open(custom_vid, "rb") as f:
        up = client.post(
            "/api/upload/4",
            data={"stopped_epoch": str(epoch)},
            files={"file": ("road4_custom_magenta.mp4", f, "video/mp4")},
        )
    assert up.status_code == 200, up.text
    up_json = up.json()
    assert up_json["custom"] is True
    assert up_json["pipeline_running"] is False

    start_resp = client.post("/api/start")
    assert start_resp.status_code == 200
    assert start_resp.json()["running"] is True
    assert start_resp.json()["sources"]["4"] == "road4_custom_magenta.mp4"

    # Authoritative registry and live pipeline MUST point to exact custom path
    expected_path = api.get_active_sources_snapshot()[4]["path"]
    assert rt.pipeline.video_paths[4] == expected_path
    assert os.path.abspath(expected_path).startswith(os.path.abspath(api.CUSTOM_UPLOAD_DIR))

    # Wait until Road 4 decoder, AI diagnostics, and SpyDetector have processed actual custom frames
    _wait_until(
        lambda: (
            4 in rt.pipeline.display_frames
            and rt.pipeline.road_diagnostics.get(4, {}).get("emergency_inference_calls", 0) > 0
            and (320, 240) in spy.seen_shapes
        ),
        timeout_s=8.0,
        msg="Road 4 decoded + AI inference custom frames",
    )

    # 1. Verify decoder display frame pixels directly
    _assert_matches_solid_bgr(rt.pipeline.display_frames[4], magenta, "Decoder display_frames[4]")

    # 2. Verify SpyDetector actually ran inference on the SOLID-MAGENTA 320x240 frame
    magenta_ai_frames = [fr for fr in spy.seen_frames if fr.shape[:2] == (240, 320)]
    assert magenta_ai_frames, "AI detector never received the 320x240 custom Road 4 frame"
    _assert_matches_solid_bgr(magenta_ai_frames[0], magenta, "SpyDetector AI input Road 4")

    # 3. Verify live MJPEG stream /api/video/4 delivers actual SOLID-MAGENTA JPEG pixels
    mjpeg_img = asyncio.run(_read_live_mjpeg_frame(client, 4))
    assert mjpeg_img.shape[:2] == (240, 320)
    _assert_matches_solid_bgr(mjpeg_img, magenta, "Live MJPEG /api/video/4")

    # 4. Verify Roads 1, 2, 3 still point to original defaults and decode default sources
    snap = api.get_active_sources_snapshot()
    for rid in (1, 2, 3):
        assert snap[rid]["custom"] is False
        assert rt.pipeline.video_paths[rid].endswith(f"road{rid}.mp4")

    assert client.post("/api/stop").status_code == 200


def test_02_upload_and_reset_rejected_while_running_without_interrupting_stream(live_runtime_client, tmp_path):
    """Upload & Reset MUST fail closed with 409 while RUNNING and never stop/corrupt live streams."""
    client, rt, _ = live_runtime_client
    blue = (255, 0, 0)
    vid = _make_solid_mp4(tmp_path / "attempt_while_running.mp4", blue)

    assert client.post("/api/start").status_code == 200
    assert api.get_runtime_status() == "RUNNING"
    assert api.get_runtime_stopped_epoch() == 0

    with open(vid, "rb") as f:
        up = client.post(
            "/api/upload/4",
            files={"file": ("attempt_while_running.mp4", f, "video/mp4")},
        )
    assert up.status_code == 409
    assert "STOPPED" in up.json()["detail"].upper()

    rst = client.post("/api/reset_sources")
    assert rst.status_code == 409
    assert "STOPPED" in rst.json()["detail"].upper()

    # Pipeline MUST remain running undisturbed and Road 4 source MUST stay default
    assert rt.pipeline.is_running is True
    assert api.get_runtime_status() == "RUNNING"
    assert api.get_active_sources_snapshot()[4]["custom"] is False
    assert api.get_active_sources_snapshot()[4]["filename"] == "road4.mp4"

    assert client.post("/api/stop").status_code == 200


def test_03_stale_upload_from_running_or_prior_epoch_rejected_after_stop(live_runtime_client, tmp_path):
    """
    Reproduce user clicking SELECT VIDEO while RUNNING (or before a START->STOP cycle)
    and submitting after STOPPED: stale epoch / 0 epoch MUST be rejected (409).
    """
    client, rt, _ = live_runtime_client
    vid = _make_solid_mp4(tmp_path / "stale_epoch.mp4", (0, 255, 255))

    initial_epoch = api.get_runtime_stopped_epoch()
    assert client.post("/api/start").status_code == 200
    stop_res = client.post("/api/stop")
    assert stop_res.status_code == 200
    new_epoch = stop_res.json()["stopped_epoch"]
    assert new_epoch > initial_epoch

    # Case A: Dialog opened while RUNNING (stopped_epoch=0) then submitted after STOP -> 409
    with open(vid, "rb") as f:
        r_zero = client.post(
            "/api/upload/4",
            data={"stopped_epoch": "0"},
            files={"file": ("stale_epoch.mp4", f, "video/mp4")},
        )
    assert r_zero.status_code == 409
    assert api.get_active_sources_snapshot()[4]["custom"] is False

    # Case B: Dialog opened in an older STOPPED epoch (before START -> STOP) -> 409
    with open(vid, "rb") as f:
        r_old = client.post(
            "/api/upload/4",
            data={"stopped_epoch": str(initial_epoch)},
            files={"file": ("stale_epoch.mp4", f, "video/mp4")},
        )
    assert r_old.status_code == 409
    assert api.get_active_sources_snapshot()[4]["custom"] is False

    # Case C: Fresh upload with current STOPPED epoch succeeds
    with open(vid, "rb") as f:
        r_ok = client.post(
            "/api/upload/4",
            data={"stopped_epoch": str(new_epoch)},
            files={"file": ("stale_epoch.mp4", f, "video/mp4")},
        )
    assert r_ok.status_code == 200
    assert api.get_active_sources_snapshot()[4]["custom"] is True


def test_04_concurrent_state_change_mid_upload_aborts_atomically(live_runtime_client, tmp_path, monkeypatch):
    """If runtime transitions out of STOPPED while upload chunks are streaming, upload aborts cleanly."""
    client, _, _ = live_runtime_client
    vid = _make_solid_mp4(tmp_path / "race_video.mp4", (0, 128, 255))
    upload_dir = Path(api.CUSTOM_UPLOAD_DIR)
    before_files = {p.name for p in upload_dir.iterdir()}

    from starlette.datastructures import UploadFile as StarletteUploadFile

    orig_read = StarletteUploadFile.read

    async def racing_read(self, size: int = -1):
        chunk = await orig_read(self, size)
        # Flip runtime status to STARTING mid-upload stream
        if api.get_runtime_status() == "STOPPED":
            api.set_runtime_status("STARTING", None)
        return chunk

    monkeypatch.setattr(StarletteUploadFile, "read", racing_read)

    with open(vid, "rb") as f:
        resp = client.post(
            "/api/upload/4",
            files={"file": ("race_video.mp4", f, "video/mp4")},
        )
    assert resp.status_code == 409
    assert api.get_active_sources_snapshot()[4]["custom"] is False

    # Zero leftover temp or final files in CUSTOM_UPLOAD_DIR
    after_files = {p.name for p in upload_dir.iterdir()}
    assert after_files == before_files
    api.set_runtime_status("STOPPED", None)


def test_05_custom_source_persists_across_stop_start_and_replaces_and_resets(live_runtime_client, tmp_path):
    """STOP->START preserves custom source; new upload replaces cleanly; Reset restores default."""
    client, rt, spy = live_runtime_client
    blue = (255, 0, 0)
    cyan = (255, 255, 0)
    vid_blue = _make_solid_mp4(tmp_path / "road4_blue.mp4", blue, width=320, height=240)
    vid_cyan = _make_solid_mp4(tmp_path / "road4_cyan.mp4", cyan, width=416, height=256)

    # 1. Upload BLUE and start
    with open(vid_blue, "rb") as f:
        assert client.post("/api/upload/4", files={"file": ("road4_blue.mp4", f, "video/mp4")}).status_code == 200

    assert client.post("/api/start").status_code == 200
    _wait_until(lambda: 4 in rt.pipeline.display_frames, msg="Road 4 BLUE frame")
    _assert_matches_solid_bgr(asyncio.run(_read_live_mjpeg_frame(client, 4)), blue, "First start BLUE")
    assert client.post("/api/stop").status_code == 200

    # 2. Restart WITHOUT re-uploading -> BLUE must persist
    spy.seen_frames.clear()
    spy.seen_shapes.clear()
    assert client.post("/api/start").status_code == 200
    _wait_until(lambda: (320, 240) in spy.seen_shapes, msg="Restart sees persisted BLUE AI frame")
    _assert_matches_solid_bgr(asyncio.run(_read_live_mjpeg_frame(client, 4)), blue, "Second start persisted BLUE")
    assert client.post("/api/stop").status_code == 200

    # 3. Replace custom source with CYAN -> must replace cleanly without JPEG/decoder bleed
    with open(vid_cyan, "rb") as f:
        assert client.post("/api/upload/4", files={"file": ("road4_cyan.mp4", f, "video/mp4")}).status_code == 200

    spy.seen_frames.clear()
    spy.seen_shapes.clear()
    assert client.post("/api/start").status_code == 200
    _wait_until(lambda: (416, 256) in spy.seen_shapes, msg="AI sees replaced 416x256 CYAN frame")
    mjpeg_cyan = asyncio.run(_read_live_mjpeg_frame(client, 4))
    assert mjpeg_cyan.shape[:2] == (256, 416)
    _assert_matches_solid_bgr(mjpeg_cyan, cyan, "Replaced CYAN MJPEG")
    cyan_ai = [fr for fr in spy.seen_frames if fr.shape[:2] == (256, 416)]
    assert cyan_ai
    _assert_matches_solid_bgr(cyan_ai[0], cyan, "Replaced CYAN AI frame")
    assert client.post("/api/stop").status_code == 200

    # 4. Reset restores original default uploads/road4.mp4
    rst = client.post("/api/reset_sources")
    assert rst.status_code == 200
    assert rst.json()["sources"]["4"]["custom"] is False
    assert rst.json()["sources"]["4"]["filename"] == "road4.mp4"

    spy.seen_frames.clear()
    spy.seen_shapes.clear()
    start_default = client.post("/api/start")
    assert start_default.status_code == 200
    assert start_default.json()["sources"]["4"] == "road4.mp4"
    _wait_until(lambda: 4 in rt.pipeline.display_frames, msg="Reset default road4 frame")
    assert rt.pipeline.video_paths[4].endswith("road4.mp4")
    # Default road4.mp4 is 480x864 portrait (distinct from 416x256 custom)
    mjpeg_default = asyncio.run(_read_live_mjpeg_frame(client, 4))
    assert mjpeg_default.shape[:2] == (864, 480)
    assert client.post("/api/stop").status_code == 200


def test_06_multi_road_isolation(live_runtime_client, tmp_path):
    """Uploading custom videos to Road 2 and Road 4 isolates Roads 1 and 3 cleanly."""
    client, rt, spy = live_runtime_client
    green = (0, 255, 0)
    red = (0, 0, 255)
    vid_r2 = _make_solid_mp4(tmp_path / "r2_green.mp4", green, width=320, height=240)
    vid_r4 = _make_solid_mp4(tmp_path / "r4_red.mp4", red, width=384, height=288)

    with open(vid_r2, "rb") as f2:
        assert client.post("/api/upload/2", files={"file": ("r2_green.mp4", f2, "video/mp4")}).status_code == 200
    with open(vid_r4, "rb") as f4:
        assert client.post("/api/upload/4", files={"file": ("r4_red.mp4", f4, "video/mp4")}).status_code == 200

    assert client.post("/api/start").status_code == 200
    _wait_until(lambda: all(r in rt.pipeline.display_frames for r in (1, 2, 3, 4)), msg="all 4 roads decoding")
    _wait_until(
        lambda: (320, 240) in spy.seen_shapes and (384, 288) in spy.seen_shapes,
        timeout_s=8.0,
        msg="AI sees both custom Road 2 and Road 4 shapes",
    )

    _assert_matches_solid_bgr(asyncio.run(_read_live_mjpeg_frame(client, 2)), green, "Road 2 custom GREEN")
    _assert_matches_solid_bgr(asyncio.run(_read_live_mjpeg_frame(client, 4)), red, "Road 4 custom RED")

    # Roads 1 and 3 remain original defaults (640x360 and 360x640)
    m1 = asyncio.run(_read_live_mjpeg_frame(client, 1))
    m3 = asyncio.run(_read_live_mjpeg_frame(client, 3))
    assert m1.shape[:2] == (360, 640)
    assert m3.shape[:2] == (640, 360)
    assert api.get_active_sources_snapshot()[1]["custom"] is False
    assert api.get_active_sources_snapshot()[3]["custom"] is False
    assert client.post("/api/stop").status_code == 200


def test_07_broken_custom_source_surfaces_error_and_failed_upload_preserves_prior(live_runtime_client, tmp_path):
    """Never silently fall back to default on broken custom source; invalid upload preserves prior source."""
    client, rt, _ = live_runtime_client
    yellow = (0, 255, 255)
    valid_vid = _make_solid_mp4(tmp_path / "valid_yellow.mp4", yellow)

    with open(valid_vid, "rb") as f:
        up = client.post("/api/upload/4", files={"file": ("valid_yellow.mp4", f, "video/mp4")})
    assert up.status_code == 200
    saved_path = up.json()["saved_path"]

    # Subsequent corrupt upload MUST NOT clobber valid_yellow.mp4
    bad_up = client.post("/api/upload/4", files={"file": ("broken.mp4", b"NOT_A_VIDEO", "video/mp4")})
    assert bad_up.status_code == 400
    assert api.get_active_sources_snapshot()[4]["filename"] == "valid_yellow.mp4"
    assert api.get_active_sources_snapshot()[4]["path"] == saved_path

    # If custom file disappears before START, START fails explicitly (NEVER silent fallback to road4.mp4)
    os.remove(saved_path)
    start_err = client.post("/api/start")
    assert start_err.status_code == 500
    err_json = start_err.json()
    assert err_json["runtime_status"] == "ERROR"
    assert "Road 4" in err_json["detail"]
    assert rt.pipeline is None or not rt.pipeline.is_running

    # STOP resets cleanly from ERROR back to STOPPED
    stop_res = client.post("/api/stop")
    assert stop_res.status_code == 200
    assert stop_res.json()["runtime_status"] == "STOPPED"


def test_08_frontend_html_preserved_and_js_upload_guards_present():
    """Dashboard HTML keeps exact existing IDs/labels while script.js enforces STOPPED upload guards."""
    html = (ROOT_DIR / "dashboard" / "static" / "index.html").read_text(encoding="utf-8")
    js = (ROOT_DIR / "dashboard" / "static" / "script.js").read_text(encoding="utf-8")

    for rid in (1, 2, 3, 4):
        assert f'id="upload-card-{rid}"' in html
        assert f'id="file-input-{rid}"' in html
        assert f'for="file-input-{rid}"' in html
    assert "SELECT VIDEO" in html
    assert "RESET ALL TO DEFAULT VIDEOS" in html
    assert 'id="btn-reset-sources"' in html

    # Script guards upload & reset availability strictly on STOPPED state and epoch
    assert "updateUploadControlsAvailability" in js
    assert "pendingUploadContext" in js
    assert "initiatedWhileStopped" in js
    assert "stopped_epoch" in js
    assert "Uploads are only allowed while STOPPED" in js
