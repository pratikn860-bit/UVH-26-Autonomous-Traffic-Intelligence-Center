"""
dashboard/auth.py
=================
Server-side Administrator authentication, HMAC-signed session cookies,
and stateful session tracking/revocation for the UVH-26 dashboard.

Security properties:
- Requires `UVH_ADMIN_USER`, `UVH_ADMIN_PASSWORD`, and `UVH_SESSION_SECRET`.
- Fails closed whenever required environment variables are missing or empty.
- No default credentials or predictable fallback signing secrets.
- Constant-time credential and signature verification via `hmac.compare_digest`.
- Server-side session table with immediate revocation on logout and 8h expiry (28,800s).
- Cookies set HttpOnly, SameSite=Lax, Max-Age=28800, and Secure over HTTPS.
- Strictly rejects tokens in URL query strings.
- Supports `UVH_DISABLE_AUTH=1` strictly within an active pytest execution.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import hmac
import math
import os
import secrets
import sys
import threading
import time
from typing import Optional

from fastapi import HTTPException, Request, Response

SESSION_COOKIE_NAME = "uvh_session"
SESSION_TTL_SEC = 28800  # 8 hours


def _is_pytest_process() -> bool:
    """True only when executing inside an active pytest test run."""
    return (
        "pytest" in sys.modules
        and "_pytest" in sys.modules
        and bool(os.environ.get("PYTEST_CURRENT_TEST", "").strip())
    )


def is_auth_bypassed_for_tests() -> bool:
    """Explicit test-only bypass flag; requires UVH_DISABLE_AUTH=1 inside active pytest."""
    return os.environ.get("UVH_DISABLE_AUTH", "") == "1" and _is_pytest_process()


def _get_required_env() -> Optional[tuple[str, str, str]]:
    """Return (admin_user, admin_password, session_secret) or None if unconfigured."""
    user = os.environ.get("UVH_ADMIN_USER", "")
    password = os.environ.get("UVH_ADMIN_PASSWORD", "")
    secret = os.environ.get("UVH_SESSION_SECRET", "")
    if not user.strip() or not password or not secret.strip():
        return None
    return user, password, secret


def is_auth_configured() -> bool:
    """True only when all three authentication environment variables are configured."""
    return _get_required_env() is not None


def verify_admin_credentials(username: str, password: str) -> bool:
    """Verify administrator credentials in constant time; fails closed if unconfigured."""
    cfg = _get_required_env()
    if cfg is None:
        return False
    expected_user, expected_password, _ = cfg
    if not isinstance(username, str) or not isinstance(password, str):
        return False

    # Compare SHA-256 digests in constant time so byte lengths never leak via timing.
    u_given = hashlib.sha256(username.encode("utf-8")).digest()
    u_expect = hashlib.sha256(expected_user.encode("utf-8")).digest()
    p_given = hashlib.sha256(password.encode("utf-8")).digest()
    p_expect = hashlib.sha256(expected_password.encode("utf-8")).digest()

    user_ok = hmac.compare_digest(u_given, u_expect)
    pass_ok = hmac.compare_digest(p_given, p_expect)
    return bool(user_ok and pass_ok)


class SessionManager:
    """Thread-safe server-side session store paired with HMAC-SHA256 cookie signing."""

    def __init__(self, ttl_sec: int = SESSION_TTL_SEC) -> None:
        self.ttl_sec = ttl_sec
        self._lock = threading.RLock()
        self._sessions: dict[str, float] = {}  # sid -> expires_at (epoch seconds)

    def _sign(self, sid: str, secret: str) -> str:
        return hmac.new(secret.encode("utf-8"), sid.encode("ascii"), hashlib.sha256).hexdigest()

    def _prune_expired_locked(self, now: float) -> None:
        expired = [sid for sid, exp in self._sessions.items() if now >= exp]
        for sid in expired:
            self._sessions.pop(sid, None)

    def create_session(self, now: Optional[float] = None) -> tuple[str, str]:
        """Create a cryptographically random server-side session and signed token."""
        cfg = _get_required_env()
        if cfg is None:
            raise RuntimeError("Authentication environment variables are not configured.")
        _, _, secret = cfg
        current = time.time() if now is None else now
        sid = secrets.token_urlsafe(32)
        with self._lock:
            self._prune_expired_locked(current)
            self._sessions[sid] = current + self.ttl_sec
        sig = self._sign(sid, secret)
        return sid, f"{sid}.{sig}"

    def verify_token(self, token: Optional[str], now: Optional[float] = None) -> Optional[str]:
        """Validate HMAC signature, server-side session existence, and expiry."""
        cfg = _get_required_env()
        if cfg is None or not token or not isinstance(token, str) or "." not in token:
            return None
        _, _, secret = cfg
        sid, sig = token.rsplit(".", 1)
        if not sid or not sig:
            return None

        expected_sig = self._sign(sid, secret)
        if not hmac.compare_digest(sig.encode("ascii"), expected_sig.encode("ascii")):
            return None

        current = time.time() if now is None else now
        with self._lock:
            expires_at = self._sessions.get(sid)
            if expires_at is None:
                return None
            if current >= expires_at:
                self._sessions.pop(sid, None)
                return None
            return sid

    def invalidate_token(self, token: Optional[str]) -> bool:
        """Immediately revoke the server-side session matching this signed token."""
        if not token or not isinstance(token, str) or "." not in token:
            return False
        cfg = _get_required_env()
        sid, sig = token.rsplit(".", 1)
        if not sid or not sig:
            return False
        if cfg is not None:
            _, _, secret = cfg
            expected_sig = self._sign(sid, secret)
            if not hmac.compare_digest(sig.encode("ascii"), expected_sig.encode("ascii")):
                return False
        with self._lock:
            return self._sessions.pop(sid, None) is not None

    def clear_all(self) -> None:
        with self._lock:
            self._sessions.clear()
        login_rate_limiter.clear_all()


class LoginRateLimiter:
    """Thread-safe sliding-window per-client failed-login rate limiter."""

    def __init__(self, max_failures: int = 10, window_sec: float = 60.0) -> None:
        self.max_failures = max_failures
        self.window_sec = window_sec
        self._lock = threading.Lock()
        self._failures: dict[str, list[float]] = defaultdict(list)

    def _prune_locked(self, client_key: str, now: float) -> list[float]:
        cutoff = now - self.window_sec
        entries = [ts for ts in self._failures.get(client_key, []) if ts > cutoff]
        if entries:
            self._failures[client_key] = entries
        else:
            self._failures.pop(client_key, None)
        return entries

    def check_blocked(self, client_key: str, now: Optional[float] = None) -> int:
        """Return Retry-After seconds (>0) if client is currently rate-limited, else 0."""
        current = time.monotonic() if now is None else now
        with self._lock:
            entries = self._prune_locked(client_key, current)
            if len(entries) >= self.max_failures:
                oldest = entries[0]
                return max(1, int(math.ceil((oldest + self.window_sec) - current)))
            return 0

    def record_failure(self, client_key: str, now: Optional[float] = None) -> int:
        """Record a failed login attempt and return remaining attempts before lockout."""
        current = time.monotonic() if now is None else now
        with self._lock:
            entries = self._prune_locked(client_key, current)
            entries.append(current)
            self._failures[client_key] = entries
            return max(0, self.max_failures - len(entries))

    def reset(self, client_key: str) -> None:
        with self._lock:
            self._failures.pop(client_key, None)

    def clear_all(self) -> None:
        with self._lock:
            self._failures.clear()


login_rate_limiter = LoginRateLimiter()
session_manager = SessionManager()


def get_client_ip(request: Request) -> str:
    """Resolve client IP without trusting spoofable X-Forwarded-For unless enabled."""
    trust_proxy = os.environ.get("UVH_TRUST_PROXY", "").strip().lower() in ("1", "true", "yes")
    if trust_proxy:
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            return xff.split(",")[0].strip() or "unknown"
    client = getattr(request, "client", None)
    host = getattr(client, "host", None) if client else None
    return str(host or "unknown")


def is_https_request(request: Request) -> bool:
    """Detect direct HTTPS or TLS-terminating reverse proxy scheme."""
    if getattr(request.url, "scheme", "").lower() == "https":
        return True
    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    first_proto = forwarded_proto.split(",")[0].strip().lower()
    return first_proto == "https"


def set_session_cookie(response: Response, token: str, request: Request) -> None:
    """Attach hardened HttpOnly session cookie with 8-hour Max-Age."""
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SEC,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
    )


def clear_session_cookie(response: Response, request: Request) -> None:
    """Expire and remove the session cookie in the browser."""
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
    )


def is_authenticated_request(request: Request) -> bool:
    """True when request carries a valid active server-side session cookie (or test bypass)."""
    if is_auth_bypassed_for_tests():
        return True
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return session_manager.verify_token(token) is not None


def require_admin_session(request: Request) -> str:
    """FastAPI dependency enforcing valid Admin authentication on protected routes."""
    if is_auth_bypassed_for_tests():
        return "test-bypass"
    token = request.cookies.get(SESSION_COOKIE_NAME)
    sid = session_manager.verify_token(token)
    if sid is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    return sid
