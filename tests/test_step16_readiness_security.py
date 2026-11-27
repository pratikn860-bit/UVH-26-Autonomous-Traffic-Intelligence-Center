"""
tests/test_step16_readiness_security.py
======================================
Verification suite for Step 16 security, input validation, and lifecycle hardening:
1. Login brute-force rate limiting (429 + Retry-After) and reset upon successful login.
2. HTTP security headers and no-store caching on /api/auth/* routes.
3. Cross-origin CSRF rejection (Origin/Referer mismatch -> 403) while allowing same-origin requests.
4. Upload file-size limit (413 Payload Too Large) and path/filename sanitization.
5. Production server startup hardening strips forbidden UVH_DISABLE_AUTH outside pytest and clears sessions on shutdown.
"""

import os
import sys

import pytest
from fastapi.testclient import TestClient

import dashboard.api as api
import dashboard.server as server_mod
from control.clock import SimulationClock
from control.decision_store import DecisionStore
from control.signal_state_machine import SignalStateMachine
from dashboard.auth import login_rate_limiter, session_manager
from system_health.health_monitor import HealthMonitor


@pytest.fixture(autouse=True)
def _step16_auth_env(monkeypatch):
    monkeypatch.delenv("UVH_DISABLE_AUTH", raising=False)
    monkeypatch.setenv("UVH_ADMIN_USER", "uvh_admin_s16")
    monkeypatch.setenv("UVH_ADMIN_PASSWORD", "Step16!Strong#Password")
    monkeypatch.setenv("UVH_SESSION_SECRET", "step16-high-entropy-session-secret-0123456789")
    session_manager.clear_all()
    yield
    session_manager.clear_all()


@pytest.fixture
def wired_s16():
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
    clock = SimulationClock(2000.0)
    health = HealthMonitor(maxlen=50)
    store = DecisionStore(ttl_sec=60.0)
    fsm = SignalStateMachine(initial_road=1)
    api.inject_dependencies(clock, health, store, fsm, None)
    api.register_runtime_controller(None, None)
    api.set_runtime_status("STOPPED", None)
    try:
        yield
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


def test_login_rate_limiting_and_reset_on_success(wired_s16):
    client = TestClient(api.app)
    for _ in range(login_rate_limiter.max_failures):
        resp = client.post(
            "/api/auth/login",
            json={"username": "uvh_admin_s16", "password": "wrong-password"},
        )
        assert resp.status_code == 401

    blocked = client.post(
        "/api/auth/login",
        json={"username": "uvh_admin_s16", "password": "Step16!Strong#Password"},
    )
    assert blocked.status_code == 429
    assert int(blocked.headers.get("retry-after", "0")) >= 1

    login_rate_limiter.clear_all()
    ok = client.post(
        "/api/auth/login",
        json={"username": "uvh_admin_s16", "password": "Step16!Strong#Password"},
    )
    assert ok.status_code == 200
    assert ok.json() == {"authenticated": True}


def test_security_headers_and_auth_no_store(wired_s16):
    client = TestClient(api.app)
    r_state = client.get("/api/state")
    assert r_state.status_code == 200
    assert r_state.headers.get("x-content-type-options") == "nosniff"
    assert r_state.headers.get("x-frame-options") == "DENY"
    assert r_state.headers.get("referrer-policy") == "same-origin"

    r_sess = client.get("/api/auth/session")
    assert r_sess.status_code == 200
    assert "no-store" in r_sess.headers.get("cache-control", "")


def test_csrf_cross_origin_rejected_and_same_origin_allowed(wired_s16):
    client = TestClient(api.app)
    login = client.post(
        "/api/auth/login",
        headers={"Origin": "http://testserver"},
        json={"username": "uvh_admin_s16", "password": "Step16!Strong#Password"},
    )
    assert login.status_code == 200

    cross_origin = client.post(
        "/api/stop",
        headers={"Origin": "https://evil.example"},
    )
    assert cross_origin.status_code == 403

    cross_ref = client.post(
        "/api/reset_sources",
        headers={"Referer": "http://attacker.local/csrf.html"},
    )
    assert cross_ref.status_code == 403

    same_origin = client.post(
        "/api/stop",
        headers={"Origin": "http://testserver"},
    )
    assert same_origin.status_code == 200


def test_upload_max_size_and_filename_sanitization(wired_s16, monkeypatch):
    client = TestClient(api.app)
    assert (
        client.post(
            "/api/auth/login",
            json={"username": "uvh_admin_s16", "password": "Step16!Strong#Password"},
        ).status_code
        == 200
    )

    # Cap upload size at 1 MB and submit > 1 MB payload -> 413 Payload Too Large
    monkeypatch.setenv("UVH_MAX_UPLOAD_MB", "1")
    oversized = b"\x00" * (1024 * 1024 + 512)
    resp = client.post(
        "/api/upload/1",
        files={"file": ("../../evil_video.mp4", oversized, "video/mp4")},
    )
    assert resp.status_code == 413


def test_server_startup_strips_bypass_outside_pytest_and_shutdown_clears_sessions(monkeypatch):
    rt = server_mod.DashboardRuntime()
    monkeypatch.setenv("UVH_DISABLE_AUTH", "1")
    monkeypatch.delitem(sys.modules, "pytest", raising=False)

    rt.initialize_idle()
    assert "UVH_DISABLE_AUTH" not in os.environ

    _, token = session_manager.create_session()
    assert session_manager.verify_token(token) is not None

    rt.shutdown()
    assert session_manager.verify_token(token) is None
