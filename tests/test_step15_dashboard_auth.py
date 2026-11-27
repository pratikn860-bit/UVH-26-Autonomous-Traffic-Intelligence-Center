"""
tests/test_step15_dashboard_auth.py
===================================
Verification suite for Step 15:
1. Valid administrator login & hardened cookie flags (HttpOnly, SameSite=Lax, Max-Age=28800, Secure over HTTPS).
2. Invalid credentials rejected with HTTP 401; fail-closed when env vars missing.
3. Missing authentication rejected with HTTP 401 on all protected endpoints (and query-string token rejected).
4. Logout invalidates the server-side session immediately (even if cookie is replayed).
5. Expired sessions (>= 28,800s) are rejected cleanly.
6. Public GET /api/state remains readable with unchanged schema; GET /api/auth/session returns minimal status.
7. All inventoried dashboard HTML element IDs, 4 camera tiles, controls, SSE/MJPEG flow, and local fonts preserved.
"""

import asyncio
import json
import os
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import dashboard.api as api
from control.clock import SimulationClock
from control.decision_store import DecisionStore
from control.signal_state_machine import SignalStateMachine
from dashboard.auth import SESSION_COOKIE_NAME, SESSION_TTL_SEC, session_manager
from system_health.health_monitor import HealthMonitor


PROTECTED_ENDPOINTS = [
    ("POST", "/api/start"),
    ("POST", "/api/stop"),
    ("POST", "/api/upload/1"),
    ("POST", "/api/reset_sources"),
    ("GET", "/api/sources"),
    ("GET", "/api/stream"),
    ("GET", "/api/video/1"),
    ("GET", "/api/video_old"),
]


@pytest.fixture(autouse=True)
def _auth_enabled_env(monkeypatch):
    """Ensure Step 15 tests always run with authentication enabled and fail-closed."""
    monkeypatch.delenv("UVH_DISABLE_AUTH", raising=False)
    monkeypatch.setenv("UVH_ADMIN_USER", "uvh_admin_test")
    monkeypatch.setenv("UVH_ADMIN_PASSWORD", "Super$trongPass123!")
    monkeypatch.setenv("UVH_SESSION_SECRET", "high-entropy-session-secret-0123456789abcdef")
    session_manager.clear_all()
    yield
    session_manager.clear_all()


@pytest.fixture
def wired_dashboard(monkeypatch):
    """Inject lightweight deterministic runtime dependencies for HTTP API tests."""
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
    )

    clock = SimulationClock(1000.0)
    health = HealthMonitor(maxlen=50)
    store = DecisionStore(ttl_sec=60.0)
    fsm = SignalStateMachine(initial_road=1)

    class _DummyPipeline:
        def __init__(self):
            self.is_running = False
            self.video_paths = {r: f"uploads/road{r}.mp4" for r in (1, 2, 3, 4)}
            self.display_seq = {r: 0 for r in (1, 2, 3, 4)}
            self.display_frames = {}
            self.latest_tracks = {r: [] for r in (1, 2, 3, 4)}
            self.latest_emergencies = {r: [] for r in (1, 2, 3, 4)}
            self.source_resolutions = {r: (640, 360) for r in (1, 2, 3, 4)}
            self.source_fps = {r: 25.0 for r in (1, 2, 3, 4)}
            self.ai_fps_rates = {r: 0.0 for r in (1, 2, 3, 4)}
            self.decoded_frame_counts = {r: 0 for r in (1, 2, 3, 4)}
            self.latency_stats = {}
            self.road_diagnostics = {}
            self.emergency_history = []
            self.fairness_scheduler = None
            self._decoder_threads = []

        def start(self):
            self.is_running = True
            frame = np.full((360, 640, 3), 80, dtype=np.uint8)
            for r in (1, 2, 3, 4):
                self.display_seq[r] = 1
                self.display_frames[r] = frame

        def stop(self):
            self.is_running = False
            self.display_frames.clear()
            for r in (1, 2, 3, 4):
                self.display_seq[r] = 0

        def update_video_source(self, rid, path):
            self.video_paths[rid] = path

    pipe = _DummyPipeline()
    api.inject_dependencies(clock, health, store, fsm, pipe)
    api.register_runtime_controller(None, None)
    api.set_runtime_status("STOPPED", None)
    api.set_application_mode("PROTOTYPE")

    try:
        yield pipe, store
    finally:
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
        ) = saved


def test_1_valid_admin_login_and_hardened_cookie_attributes(wired_dashboard):
    """Valid login returns 200, sets HttpOnly/SameSite=Lax/Max-Age=28800, and Secure on HTTPS."""
    client = TestClient(api.app)

    sess_before = client.get("/api/auth/session")
    assert sess_before.status_code == 200
    assert sess_before.json() == {"authenticated": False}

    resp = client.post(
        "/api/auth/login",
        json={"username": "uvh_admin_test", "password": "Super$trongPass123!"},
    )
    assert resp.status_code == 200
    assert resp.json() == {"authenticated": True}

    set_cookie = resp.headers.get("set-cookie", "")
    assert f"{SESSION_COOKIE_NAME}=" in set_cookie
    assert "HttpOnly" in set_cookie
    assert "SameSite=lax" in set_cookie or "SameSite=Lax" in set_cookie
    assert f"Max-Age={SESSION_TTL_SEC}" in set_cookie

    sess_after = client.get("/api/auth/session")
    assert sess_after.status_code == 200
    assert sess_after.json() == {"authenticated": True}

    # HTTPS request sets Secure flag cleanly
    resp_https = client.post(
        "/api/auth/login",
        headers={"x-forwarded-proto": "https"},
        json={"username": "uvh_admin_test", "password": "Super$trongPass123!"},
    )
    assert resp_https.status_code == 200
    assert "Secure" in resp_https.headers.get("set-cookie", "")


def test_2_invalid_credentials_and_missing_env_fail_closed(wired_dashboard, monkeypatch):
    """Invalid credentials return 401; missing env vars fail closed with no default login."""
    client = TestClient(api.app)

    for bad_user, bad_pass in [
        ("uvh_admin_test", "wrong-password"),
        ("wrong-user", "Super$trongPass123!"),
        ("admin", "admin"),
        ("", ""),
    ]:
        r = client.post("/api/auth/login", json={"username": bad_user, "password": bad_pass})
        assert r.status_code == 401
        assert SESSION_COOKIE_NAME not in r.cookies

    # Fail closed if any of the 3 required env vars are removed
    for var in ("UVH_ADMIN_USER", "UVH_ADMIN_PASSWORD", "UVH_SESSION_SECRET"):
        monkeypatch.delenv(var, raising=False)
        r = client.post(
            "/api/auth/login",
            json={"username": "uvh_admin_test", "password": "Super$trongPass123!"},
        )
        assert r.status_code in (401, 503)
        assert r.json().get("authenticated") is False
        assert client.get("/api/sources").status_code == 401
        monkeypatch.setenv("UVH_ADMIN_USER", "uvh_admin_test")
        monkeypatch.setenv("UVH_ADMIN_PASSWORD", "Super$trongPass123!")
        monkeypatch.setenv("UVH_SESSION_SECRET", "high-entropy-session-secret-0123456789abcdef")


def test_3_unauthenticated_access_rejected_with_401_on_all_protected_endpoints(wired_dashboard):
    """Every protected route returns HTTP 401 when unauthenticated, and query tokens are ignored."""
    client = TestClient(api.app)

    for method, path in PROTECTED_ENDPOINTS:
        if path.startswith("/api/upload"):
            resp = client.request(method, path, files={"file": ("clip.mp4", b"dummy", "video/mp4")})
        else:
            resp = client.request(method, path)
        assert resp.status_code == 401, f"{method} {path} returned {resp.status_code}, expected 401"

    # Log in to get a real signed token, then ensure passing it via URL query string STILL fails with 401
    login = client.post(
        "/api/auth/login",
        json={"username": "uvh_admin_test", "password": "Super$trongPass123!"},
    )
    token = login.cookies.get(SESSION_COOKIE_NAME)
    assert token

    anon_client = TestClient(api.app)
    for method, path in PROTECTED_ENDPOINTS:
        qs_path = f"{path}?{SESSION_COOKIE_NAME}={token}&token={token}"
        resp = anon_client.request(method, qs_path)
        assert resp.status_code == 401, f"Query-string token accepted on {method} {path}"


def test_4_logout_invalidates_server_side_session_even_if_cookie_replayed(wired_dashboard):
    """Logging out revokes the server-side session immediately; replaying old cookie fails with 401."""
    client = TestClient(api.app)
    login = client.post(
        "/api/auth/login",
        json={"username": "uvh_admin_test", "password": "Super$trongPass123!"},
    )
    assert login.status_code == 200
    captured_cookie = login.cookies.get(SESSION_COOKIE_NAME)
    assert captured_cookie

    # Works before logout
    assert client.get("/api/sources").status_code == 200

    # Logout invalidates server-side session
    out = client.post("/api/auth/logout")
    assert out.status_code == 200
    assert out.json() == {"authenticated": False}
    assert client.get("/api/auth/session").json() == {"authenticated": False}
    assert client.get("/api/sources").status_code == 401

    # Replay exact previously-valid signed cookie in a separate client -> MUST fail with 401
    replay_client = TestClient(api.app)
    replay_client.cookies.set(SESSION_COOKIE_NAME, captured_cookie)
    assert replay_client.get("/api/sources").status_code == 401
    assert replay_client.post("/api/start").status_code == 401


def test_5_expired_sessions_are_rejected(wired_dashboard, monkeypatch):
    """Sessions older than 28,800s expire and are rejected cleanly with HTTP 401."""
    client = TestClient(api.app)
    base_t = 1_700_000_000.0
    monkeypatch.setattr("dashboard.auth.time.time", lambda: base_t)

    login = client.post(
        "/api/auth/login",
        json={"username": "uvh_admin_test", "password": "Super$trongPass123!"},
    )
    assert login.status_code == 200
    assert client.get("/api/sources").status_code == 200

    # Advance clock past 28,800s TTL
    monkeypatch.setattr("dashboard.auth.time.time", lambda: base_t + SESSION_TTL_SEC + 1.0)
    assert client.get("/api/auth/session").json() == {"authenticated": False}
    assert client.get("/api/sources").status_code == 401
    assert client.post("/api/start").status_code == 401


def test_6_public_state_and_authenticated_controls_streams(wired_dashboard):
    """GET /api/state stays public; authenticated admin can use START, STOP, streams, and SSE."""
    pipe, _ = wired_dashboard
    client = TestClient(api.app)

    # Public /api/state readable before login with full schema preserved
    state_resp = client.get("/api/state")
    assert state_resp.status_code == 200
    data = state_resp.json()
    for key in (
        "timestamp",
        "application_mode",
        "runtime_status",
        "verified_streams",
        "total_streams",
        "system_mode",
        "signal",
        "decision",
        "roads",
        "emergencies",
        "emergency_history",
        "telemetry",
    ):
        assert key in data

    # Authenticate and verify protected START, sources, video MJPEG, SSE, and STOP
    assert client.post(
        "/api/auth/login",
        json={"username": "uvh_admin_test", "password": "Super$trongPass123!"},
    ).status_code == 200

    assert client.get("/api/sources").status_code == 200
    start_resp = client.post("/api/start")
    assert start_resp.status_code == 200
    assert start_resp.json()["running"] is True

    # Verify /api/video/1..4 & /api/stream with authenticated cookie & dependency check
    session_cookie = client.cookies.get(SESSION_COOKIE_NAME)
    assert session_cookie

    from starlette.requests import Request
    from dashboard.auth import require_admin_session

    async def _recv():
        return {"type": "http.request", "body": b"", "more_body": False}

    cookie_hdr = [(b"cookie", f"{SESSION_COOKIE_NAME}={session_cookie}".encode("ascii"))]

    async def _read_mjpeg(rid: int):
        req = Request({"type": "http", "method": "GET", "path": f"/api/video/{rid}", "headers": cookie_hdr}, receive=_recv)
        assert require_admin_session(req)
        resp = await api.video_feed_road(rid, req)
        gen = resp.body_iterator
        chunk = await gen.__anext__()
        await gen.aclose()
        raw = chunk if isinstance(chunk, bytes) else chunk.encode()
        soi = raw.find(b"\xff\xd8")
        eoi = raw.find(b"\xff\xd9", soi + 2 if soi >= 0 else 0)
        assert soi != -1 and eoi != -1
        img = cv2.imdecode(np.frombuffer(raw[soi : eoi + 2], dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img is not None

    async def _read_sse():
        req = Request({"type": "http", "method": "GET", "path": "/api/stream", "headers": cookie_hdr}, receive=_recv)
        assert require_admin_session(req)
        resp = await api.state_stream(req)
        item = await resp.body_iterator.__anext__()
        await resp.body_iterator.aclose()
        payload = json.loads(item["data"])
        assert payload["runtime_status"] == "RUNNING"

    for rid in (1, 2, 3, 4):
        asyncio.run(_read_mjpeg(rid))
    asyncio.run(_read_sse())

    stop_resp = client.post("/api/stop")
    assert stop_resp.status_code == 200
    assert stop_resp.json()["running"] is False


def test_7_html_ids_local_fonts_and_auth_root_view_preserved(wired_dashboard):
    """Verify login/dashboard HTML toggling, local-only fonts, and all inventoried element IDs."""
    client = TestClient(api.app)

    unauth_html = client.get("/").text
    assert 'data-auth-state="unauthenticated"' in unauth_html
    assert 'id="login-screen" class="login-screen"' in unauth_html
    assert 'id="dashboard-shell" class="dashboard-container is-hidden"' in unauth_html

    # Local fonts only (no external CDN font links)
    assert "fonts.googleapis.com" not in unauth_html

    # Login and confirm authenticated SSR root reveals dashboard shell
    assert client.post(
        "/api/auth/login",
        json={"username": "uvh_admin_test", "password": "Super$trongPass123!"},
    ).status_code == 200
    auth_html = client.get("/").text
    assert 'data-auth-state="authenticated"' in auth_html
    assert 'id="login-screen" class="login-screen is-hidden"' in auth_html
    assert 'id="dashboard-shell" class="dashboard-container"' in auth_html

    required_ids = [
        # Login & Logout
        "login-screen", "login-form", "login-username", "login-password", "toggle-password", "login-error", "btn-login", "btn-logout",
        # Alerts & Banners
        "active-emergency-alert", "alert-road", "alert-type", "alert-conf", "alert-priority", "alert-signal", "alert-status", "alert-time",
        "system-mode-banner", "system-mode", "degraded-reasons",
        # Header & Controls
        "btn-start", "btn-stop",
        # Uploads
        "upload-status-badge", "btn-reset-sources", "upload-msg",
        "upload-card-1", "upload-card-2", "upload-card-3", "upload-card-4",
        "source-tag-1", "source-tag-2", "source-tag-3", "source-tag-4",
        "upload-filename-1", "upload-filename-2", "upload-filename-3", "upload-filename-4",
        "file-input-1", "file-input-2", "file-input-3", "file-input-4",
        # Cameras
        "live-streams-badge", "vc-1", "vc-2", "vc-3", "vc-4", "cam-img-1", "cam-img-2", "cam-img-3", "cam-img-4",
        # Signals & FSM
        "signal-timer-badge", "fsm-remaining-sec", "road-state-1", "road-state-2", "road-state-3", "road-state-4",
        "r1-text", "r2-text", "r3-text", "r4-text", "fsm-active-state", "fsm-current-green", "fsm-target-road", "fsm-max-duration",
        # Decision & History
        "decision-card", "decision-reason", "decision-explanation", "history-count", "emergency-history-tbody",
        # Right Column
        "emergency-panel", "emergency-count", "emergency-list", "road-metrics-container", "system-health-grid",
        "sh-system", "sh-streams", "sh-traffic-model", "sh-emergency-model", "sh-sort", "sh-fsm", "sh-decision", "sh-docker",
        "connection-status", "server-time", "video-fps-value", "ai-fps-value", "dash-refresh-value",
        "latency-value", "ai-latency-value", "emg-delay-value", "drop-rate-value", "queue-depth-value", "timeline-list",
    ]
    for el_id in required_ids:
        assert f'id="{el_id}"' in auth_html, f"Missing required HTML element id={el_id}"


def test_8_auth_bypass_rejected_outside_pytest_context(wired_dashboard, monkeypatch):
    """UVH_DISABLE_AUTH=1 must never bypass authentication outside active pytest execution."""
    import sys
    from dashboard.auth import is_auth_bypassed_for_tests

    client = TestClient(api.app)
    monkeypatch.setenv("UVH_DISABLE_AUTH", "1")

    # Sanity: inside active pytest with UVH_DISABLE_AUTH=1 explicitly set, test-only helper works
    assert is_auth_bypassed_for_tests() is True

    # Simulate non-pytest execution (missing PYTEST_CURRENT_TEST)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert is_auth_bypassed_for_tests() is False
    for method, path in PROTECTED_ENDPOINTS:
        if path.startswith("/api/upload"):
            r = client.request(method, path, files={"file": ("clip.mp4", b"0000", "video/mp4")})
        else:
            r = client.request(method, path)
        assert r.status_code == 401, f"Auth bypassed without PYTEST_CURRENT_TEST on {method} {path}"

    # Also simulate missing pytest module in sys.modules even if PYTEST_CURRENT_TEST is forged
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "forged")
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    assert is_auth_bypassed_for_tests() is False
    assert client.get("/api/sources").status_code == 401
    assert client.post("/api/start").status_code == 401
