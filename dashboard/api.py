"""
dashboard/api.py
================
FastAPI routes and SSE implementation for the dashboard.
Aggregates state from core components (read-only) into a frontend-friendly DTO.
"""

import asyncio
import json
import logging
import math
import os
import shutil
import tempfile
import threading
import time
from typing import Callable, Optional
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse
import cv2

# DO NOT import core decision logic! (FairnessScheduler, EmergencyManager, etc.)
# We only import the canonical contracts.
from dashboard.auth import (
    clear_session_cookie,
    get_client_ip,
    is_auth_configured,
    is_authenticated_request,
    login_rate_limiter,
    require_admin_session,
    session_manager,
    set_session_cookie,
    verify_admin_credentials,
)
from schemas.contracts import EMERGENCY_CATEGORY_MAPPING

logger = logging.getLogger(__name__)

app = FastAPI(title="UVH-26 Dashboard API")

_UNSAFE_HTTP_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


@app.middleware("http")
async def security_and_csrf_middleware(request: Request, call_next):
    """Apply baseline HTTP security headers and reject cross-site Origin/Referer on unsafe methods."""
    if request.method in _UNSAFE_HTTP_METHODS:
        expected_host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(",")[0].strip().lower()
        allowed_origin = os.environ.get("UVH_ALLOWED_ORIGIN", "").strip().lower()
        origin = request.headers.get("origin", "").strip()
        referer = request.headers.get("referer", "").strip()
        source_url = origin or referer
        if source_url and expected_host:
            parsed = urlparse(source_url)
            source_host = parsed.netloc.lower()
            origin_full = f"{parsed.scheme.lower()}://{source_host}" if parsed.scheme and source_host else ""
            if source_host != expected_host and (not allowed_origin or origin_full != allowed_origin):
                logger.warning("[Security] Blocked cross-origin %s %s from %s (expected host=%s)", request.method, request.url.path, source_host, expected_host)
                return JSONResponse(status_code=403, content={"detail": "Cross-origin request rejected."})

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if request.url.path.startswith("/api/auth/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response

# Dedicated custom upload directory — NEVER overwrites original default videos
static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")

CUSTOM_UPLOAD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "uploads", "custom"))
os.makedirs(CUSTOM_UPLOAD_DIR, exist_ok=True)

DEFAULT_VIDEO_SOURCES = {
    1: {"path": "uploads/road1.mp4", "filename": "road1.mp4", "custom": False, "resolution": "640x360", "fps": 25.0, "duration": 15.32},
    2: {"path": "uploads/road2.mp4", "filename": "road2.mp4", "custom": False, "resolution": "3840x2160", "fps": 50.0, "duration": 44.16},
    3: {"path": "uploads/road3.mp4", "filename": "road3.mp4", "custom": False, "resolution": "360x640", "fps": 29.94, "duration": 15.43},
    4: {"path": "uploads/road4.mp4", "filename": "road4.mp4", "custom": False, "resolution": "480x864", "fps": 60.0, "duration": 10.10}
}
_sources_lock = threading.RLock()
_active_sources = {k: dict(v) for k, v in DEFAULT_VIDEO_SOURCES.items()}

# Globals populated by server.py or tests
_clock = None
_health_monitor = None
_decision_store = None
_signal_controller = None
_pipeline = None

# Application mode vs Runtime lifecycle state (Step 11)
_runtime_lock = threading.RLock()
_application_mode: str = os.environ.get("UVH_APP_MODE", "PROTOTYPE").upper() or "PROTOTYPE"
_runtime_status: str = "STOPPED"
_runtime_error: Optional[str] = None
_runtime_transition_seq: int = 1
_stopped_epoch: int = 1
_runtime_start_fn: Optional[Callable[[], dict]] = None
_runtime_stop_fn: Optional[Callable[[], dict]] = None


def set_application_mode(mode: str) -> None:
    global _application_mode
    _application_mode = (mode or "PROTOTYPE").upper()


def set_runtime_status(status: str, error: Optional[str] = None) -> None:
    global _runtime_status, _runtime_error, _runtime_transition_seq, _stopped_epoch
    with _runtime_lock:
        prev_status = _runtime_status
        _runtime_status = status
        _runtime_error = error
        if status != prev_status:
            _runtime_transition_seq += 1
            if status == "STOPPED":
                _stopped_epoch += 1


def get_runtime_status() -> str:
    return _runtime_status


def is_runtime_stopped() -> bool:
    with _runtime_lock:
        if _runtime_status != "STOPPED":
            return False
        if _pipeline is not None and getattr(_pipeline, "is_running", False):
            return False
        return True


def get_runtime_stopped_epoch() -> int:
    with _runtime_lock:
        if not is_runtime_stopped():
            return 0
        return _stopped_epoch


def get_active_sources_snapshot() -> dict:
    with _sources_lock:
        return {k: dict(v) for k, v in _active_sources.items()}


def register_runtime_controller(
    start_fn: Optional[Callable[[], dict]],
    stop_fn: Optional[Callable[[], dict]],
) -> None:
    global _runtime_start_fn, _runtime_stop_fn
    with _runtime_lock:
        _runtime_start_fn = start_fn
        _runtime_stop_fn = stop_fn


def _notify_sse() -> None:
    if _decision_store is not None and hasattr(_decision_store, "_notify_sse_listeners"):
        try:
            _decision_store._notify_sse_listeners()
        except Exception:
            pass


def inject_dependencies(clock, health_monitor, decision_store, signal_controller, pipeline=None):
    global _clock, _health_monitor, _decision_store, _signal_controller, _pipeline
    _clock = clock
    _health_monitor = health_monitor
    _decision_store = decision_store
    _signal_controller = signal_controller
    _pipeline = pipeline


def build_dashboard_state() -> dict:
    """Aggregates a read-only snapshot of the system state for the dashboard."""
    if not all([_clock, _health_monitor, _decision_store, _signal_controller]):
        return {"error": "Dependencies not injected"}

    now = _clock.now()

    # 1. Health & Mode (Single source of truth)
    health = _health_monitor.get_snapshot()

    # 2. Latest Decision
    decision, stale = _decision_store.get_latest(now)

    # 3. Signal Controller State
    phase_start = _signal_controller.get_phase_start_time()
    elapsed = (now - phase_start) if phase_start > 0 else 0.0
    active_state = _signal_controller.state
    is_emergency_phase = getattr(_signal_controller, "_current_phase_is_emergency", False)

    # Compute maximum allowed green/yellow/red duration based on state
    if active_state == "GREEN":
        max_duration = 30.0 if is_emergency_phase else 15.0
    elif active_state == "YELLOW":
        max_duration = 3.0
    elif active_state == "ALL_RED_CLEARANCE":
        max_duration = 2.0
    else:
        # FLASHING_RED_FAILSAFE — no active countdown
        max_duration = None

    if max_duration is not None:
        remaining_sec = max(0.0, max_duration - elapsed)
    else:
        remaining_sec = None

    signal_status = {
        "active_state": active_state,
        "current_green_road": _signal_controller.active_road,
        "target_road": getattr(_signal_controller, "_next_road", None),
        "phase_start_time": phase_start,
        "elapsed_time": elapsed,
        "max_duration_sec": max_duration,
        "remaining_sec": round(remaining_sec, 1) if remaining_sec is not None else None,
        "is_emergency_phase": is_emergency_phase
    }

    # Convert emergency mapping using canonical backend constant
    emergencies = []
    decision_reason = "No decision"
    selected_road = None
    road_states = []
    explanation = "INITIALIZING CONTROL LOOP"

    from control.decision_store import is_immediate_emergency_publication_enabled
    immediate_pub_enabled = is_immediate_emergency_publication_enabled()

    # Collect active emergencies from decision and/or immediate publication store
    active_emg_list = []
    if decision and decision.active_emergencies:
        active_emg_list.extend(decision.active_emergencies)

    if immediate_pub_enabled and _decision_store:
        immediate_emgs = _decision_store.get_immediate_emergencies()
        seen_keys = {(getattr(e, "road_id", None), getattr(e, "track_id", None)) for e in active_emg_list}
        for ie in immediate_emgs:
            key = (getattr(ie, "road_id", None), getattr(ie, "track_id", None))
            if key not in seen_keys:
                active_emg_list.append(ie)
                seen_keys.add(key)

    if decision:
        decision_reason = decision.decision_reason
        selected_road = decision.selected_road

        if decision_reason == "EMERGENCY_PREEMPTION":
            highest_emg = max(decision.active_emergencies, key=lambda e: getattr(e, "confidence", 0.0)) if decision.active_emergencies else None
            if highest_emg:
                cat_id = getattr(highest_emg, "category_id", 100)
                v_type = EMERGENCY_CATEGORY_MAPPING.get(cat_id, "EMERGENCY VEHICLE").upper()
                explanation = f"EMERGENCY PREEMPTION | PRIORITY: ROAD {highest_emg.road_id} | VEHICLE: {v_type} | CONFIDENCE: {highest_emg.confidence:.2f}"
            else:
                explanation = "EMERGENCY PREEMPTION OVERRIDE ACTIVE"
        else:
            explanation = f"NORMAL ROUND-ROBIN | NEXT ROAD: ROAD {selected_road} | REASON: FAIRNESS CURSOR"
        
        # Serialize road states safely
        for rs in decision.road_states:
            road_states.append({
                "road_id": rs.road_id,
                "count": rs.count,
                "pce_load": rs.pce_load,
                "density": rs.density,
                "queue_length": rs.queue_length,
                "avg_waiting_time": rs.avg_waiting_time,
                "velocity_avg": rs.velocity_avg,
                "congestion_level": rs.congestion_level,
                "road_load_score": rs.road_load_score,
                "signal_state": rs.signal_state
            })
    elif immediate_pub_enabled and active_emg_list:
        highest_emg = max(active_emg_list, key=lambda e: getattr(e, "confidence", 0.0))
        cat_id = getattr(highest_emg, "category_id", 100)
        v_type = EMERGENCY_CATEGORY_MAPPING.get(cat_id, "EMERGENCY VEHICLE").upper()
        explanation = f"EMERGENCY NOTIFICATION: {v_type} DETECTED ON ROAD {highest_emg.road_id} (CONF: {highest_emg.confidence:.2f})"
            
    # Sort emergencies: APPROACHING first, then highest confidence so primary active emergency is emergencies[0]
    sorted_emgs = sorted(
        active_emg_list,
        key=lambda ev: (ev.state == "APPROACHING", getattr(ev, "confidence", 0.0)),
        reverse=True
    ) if active_emg_list else []

    for e in sorted_emgs:
        # Map category_id to human-readable type using the canonical mapping
        cat_id = getattr(e, "category_id", -1)
        from schemas.contracts import get_emergency_category_name
        e_type = get_emergency_category_name(cat_id)
        
        emergencies.append({
            "event_id": getattr(e, "event_id", -1),
            "track_id": getattr(e, "track_id", -1),
            "type": e_type,
            "category_id": cat_id,
            "confidence": getattr(e, "confidence", 0.0),
            "road_id": getattr(e, "road_id", None),
            "state": getattr(e, "state", "UNKNOWN"),
            "timestamp": getattr(e, "timestamp", 0.0),
            "freshness": now - getattr(e, "timestamp", now)
        })

    # Emergency History from VideoPipeline
    emergency_history = getattr(_pipeline, "emergency_history", []) if _pipeline else []

    # Dynamic component status verification
    is_running = getattr(_pipeline, "is_running", False) if _pipeline else False
    active_decoders = len([t for t in getattr(_pipeline, "_decoder_threads", []) if t.is_alive()]) if _pipeline and is_running else 0
    total_streams = len(getattr(_pipeline, "video_paths", {})) if _pipeline else len(_active_sources)
    display_seq = getattr(_pipeline, "display_seq", {}) if _pipeline else {}
    display_frames = getattr(_pipeline, "display_frames", {}) if _pipeline else {}
    verified_streams = (
        sum(
            1
            for rid in getattr(_pipeline, "video_paths", {})
            if display_seq.get(rid, 0) > 0 and display_frames.get(rid) is not None
        )
        if (_pipeline and is_running)
        else 0
    )

    if _runtime_status in ("STARTING", "STOPPING", "ERROR"):
        effective_runtime_status = _runtime_status
    else:
        effective_runtime_status = "RUNNING" if is_running else "STOPPED"
    
    traffic_model_status = "ONLINE (YOLOv11-S)" if is_running else "STANDBY"
    emergency_model_status = "ONLINE (Emergency-V1)" if is_running else "STANDBY"
    for ms in health.model_statuses:
        if ms.consecutive_failures > 0:
            if "yolo" in ms.name.lower():
                traffic_model_status = f"DEGRADED ({ms.consecutive_failures} fails)"
            elif "emergency" in ms.name.lower():
                emergency_model_status = f"DEGRADED ({ms.consecutive_failures} fails)"

    fsm_state = _signal_controller.state if _signal_controller else "UNKNOWN"
    fsm_status = (
        "FAILSAFE"
        if fsm_state == "FLASHING_RED_FAILSAFE"
        else ("RUNNING" if effective_runtime_status == "RUNNING" else "STANDBY")
    )
    decision_engine_status = "RUNNING" if is_running and not stale else ("STALE" if (is_running and stale) else "STANDBY")
    
    is_docker = os.path.exists('/.dockerenv') or os.environ.get('UVH_MODE') == 'PRODUCTION'
    docker_status = "CONTAINER" if is_docker else "LOCAL"

    system_health = {
        "system": "HEALTHY" if health.system_mode in ("NORMAL", "EMERGENCY") and is_running else ("ERROR" if effective_runtime_status == "ERROR" else ("STOPPED" if not is_running else health.system_mode)),
        "video_streams": f"{verified_streams}/{total_streams} Connected" if is_running else f"0/{total_streams} Idle",
        "vehicle_model": traffic_model_status,
        "emergency_model": emergency_model_status,
        "sort_tracking": "ACTIVE" if is_running else "STANDBY",
        "signal_fsm": fsm_status,
        "decision_engine": decision_engine_status,
        "docker": docker_status
    }

    latencies = getattr(_pipeline, "latency_stats", {}) if _pipeline else {}
    fairness_sched = getattr(_pipeline, "fairness_scheduler", None) if _pipeline else None
    raw_diag = getattr(_pipeline, "road_diagnostics", {}) if _pipeline else {}
    ai_fps_map = getattr(_pipeline, "ai_fps_rates", {}) if _pipeline else {}
    decoded_map = getattr(_pipeline, "decoded_frame_counts", {}) if _pipeline else {}
    grants_map = getattr(fairness_sched, "normal_green_grants", {}) if fairness_sched else {}
    last_served_map = getattr(fairness_sched, "last_served", {}) if fairness_sched else {}

    per_road_diagnostics = {}
    inf_start_ts = getattr(_pipeline, "_inference_start_wall_ts", 0.0) if _pipeline else 0.0
    inf_elapsed_sec = max(0.001, time.time() - inf_start_ts) if inf_start_ts > 0.0 else 0.0
    src_fps_map = getattr(_pipeline, "source_fps", {}) if _pipeline else {}
    for rid in (1, 2, 3, 4):
        d_item = raw_diag.get(rid, {})
        grant_cnt = 0
        served_ts = 0.0
        for k, v in grants_map.items():
            if int(k) == rid:
                grant_cnt = int(v)
        for k, v in last_served_map.items():
            if int(k) == rid:
                served_ts = float(v)
        emg_calls = int(d_item.get("emergency_inference_calls", 0))
        trf_calls = int(d_item.get("traffic_inference_calls", 0))
        disp_cnt = int(display_seq.get(rid, 0))
        emg_cum_fps = (emg_calls / inf_elapsed_sec) if inf_elapsed_sec > 0.0 else 0.0
        trf_cum_fps = (trf_calls / inf_elapsed_sec) if inf_elapsed_sec > 0.0 else 0.0
        disp_cum_fps = (disp_cnt / inf_elapsed_sec) if inf_elapsed_sec > 0.0 else 0.0
        per_road_diagnostics[rid] = {
            "frames_captured": int(decoded_map.get(rid, d_item.get("frames_captured", 0))),
            "emergency_inference_calls": emg_calls,
            "traffic_inference_calls": trf_calls,
            "duplicate_frames_skipped": int(d_item.get("duplicate_frames_skipped", 0)),
            "emergency_inference_fps": round(emg_cum_fps, 3),
            "emergency_window_fps": round(float(ai_fps_map.get(rid, 0.0)), 3),
            "traffic_inference_fps": round(trf_cum_fps, 3),
            "camera_fps": round(float(src_fps_map.get(rid, 0.0)), 2),
            "display_fps": round(disp_cum_fps, 2),
            "total_inference_fps": round(emg_cum_fps + trf_cum_fps, 3),
            "raw_emergency_detections": int(d_item.get("raw_emergency_detections", 0)),
            "qualifying_candidates": int(d_item.get("qualifying_candidates", 0)),
            "qualified_detections": int(d_item.get("qualified_detections", 0)),
            "confirmed_emergencies": int(d_item.get("confirmed_emergencies", 0)),
            "normal_green_grants": grant_cnt,
            "last_served_timestamp": served_ts,
        }

    primary_emg = emergencies[0] if emergencies else None
    scheduling_info = {
        "current_serving_road": _signal_controller.active_road,
        "next_scheduled_road": selected_road if selected_road is not None else getattr(_signal_controller, "_next_road", None),
        "reason": "EMERGENCY PREEMPTION" if decision_reason == "EMERGENCY_PREEMPTION" else "FAIRNESS CURSOR",
        "vehicle": (primary_emg["type"].upper() if primary_emg else None),
        "confidence": (primary_emg["confidence"] if primary_emg else None),
        "emergency_confirmation_delay_ms": latencies.get("emergency_detection_delay_ms"),
    }

    telemetry = {
        "health": system_health,
        "camera": {
            "connected": health.camera_status.connected and (active_decoders > 0 if is_running else True),
            "fps": health.camera_status.fps,
            "resolution": health.camera_status.resolution
        },
        "pipeline": {
            "drop_rate": health.frame_drop_rate,
            "queue_depth": health.queue_depth,
            "frame_age_at_decision": health.frame_age_at_decision,
            "ai_fps": ai_fps_map
        },
        "per_road_diagnostics": per_road_diagnostics,
        "scheduling": scheduling_info,
        "latency": {
            "decode_to_submit_ms": latencies.get("decode_to_submit_ms", 0.0),
            "inference_ms": latencies.get("inference_ms", 0.0),
            "tracking_ms": latencies.get("tracking_ms", 0.0),
            "decision_ms": latencies.get("decision_ms", 0.0),
            "total_latency_ms": latencies.get("total_latency_ms", 0.0),
            "emergency_detection_delay_ms": latencies.get("emergency_detection_delay_ms"),
            "last_inference_ts": latencies.get("last_inference_ts", 0.0)
        },
        "fps": {
            "source_video_fps": getattr(_pipeline, "source_fps", {}) if _pipeline else {},
            "ai_inference_fps": getattr(_pipeline, "ai_fps_rates", {}) if _pipeline else {},
            "dashboard_refresh_hz": 10.0
        },
        "models": [
            {
                "name": ms.name,
                "loaded": ms.loaded,
                "consecutive_failures": ms.consecutive_failures,
                "last_latency_ms": ms.last_latency_ms
            }
            for ms in health.model_statuses
        ]
    }

    state = {
        "timestamp": now,
        "application_mode": _application_mode,
        "runtime_status": effective_runtime_status,
        "runtime_error": _runtime_error,
        "upload_allowed": is_runtime_stopped(),
        "stopped_epoch": get_runtime_stopped_epoch(),
        "verified_streams": verified_streams,
        "total_streams": total_streams,
        "system_mode": health.system_mode,
        "degraded_reasons": health.degraded_reasons,
        "signal": signal_status,
        "decision": {
            "selected_road": selected_road,
            "reason": decision_reason,
            "explanation": explanation,
            "stale": stale
        },
        "roads": road_states,
        "emergencies": emergencies,
        "emergency_history": emergency_history,
        "telemetry": telemetry
    }
    
    return state


class LoginPayload(BaseModel):
    username: str = ""
    password: str = ""


@app.post("/api/auth/login")
def auth_login(payload: LoginPayload, request: Request):
    """Verify Admin credentials fail-closed and issue a signed HttpOnly session cookie."""
    if not is_auth_configured():
        logger.warning("[Auth] Login rejected: authentication environment variables not configured.")
        return JSONResponse(
            status_code=503,
            content={"authenticated": False, "detail": "Server authentication is not configured."},
        )

    client_ip = get_client_ip(request)
    retry_after = login_rate_limiter.check_blocked(client_ip)
    if retry_after > 0:
        logger.warning("[Auth] Rate-limited login attempt from %s (retry_after=%ss).", client_ip, retry_after)
        return JSONResponse(
            status_code=429,
            content={"authenticated": False, "detail": "Too many failed login attempts. Try again shortly."},
            headers={"Retry-After": str(retry_after)},
        )

    if not verify_admin_credentials(payload.username, payload.password):
        remaining = login_rate_limiter.record_failure(client_ip)
        logger.warning("[Auth] Invalid login attempt from %s (remaining_before_lockout=%d).", client_ip, remaining)
        return JSONResponse(
            status_code=401,
            content={"authenticated": False, "detail": "Invalid administrator credentials."},
        )

    login_rate_limiter.reset(client_ip)
    _, token = session_manager.create_session()
    logger.info("[Auth] Administrator session started from %s.", client_ip)
    resp = JSONResponse(status_code=200, content={"authenticated": True})
    set_session_cookie(resp, token, request)
    return resp


@app.post("/api/auth/logout")
def auth_logout(request: Request):
    """Invalidate the active server-side session and clear the session cookie."""
    token = request.cookies.get("uvh_session")
    revoked = session_manager.invalidate_token(token)
    if revoked:
        logger.info("[Auth] Administrator session terminated from %s.", get_client_ip(request))
    resp = JSONResponse(status_code=200, content={"authenticated": False})
    clear_session_cookie(resp, request)
    return resp


@app.get("/api/auth/session")
def auth_session(request: Request):
    """Return minimal session authentication status."""
    return {"authenticated": is_authenticated_request(request)}


@app.get("/")
def read_root(request: Request):
    authenticated = is_authenticated_request(request)
    with open(os.path.join(static_dir, "index.html"), "r", encoding="utf-8") as f:
        html = f.read()
    if authenticated:
        html = html.replace('data-auth-state="unauthenticated"', 'data-auth-state="authenticated"', 1)
        html = html.replace('id="login-screen" class="login-screen"', 'id="login-screen" class="login-screen is-hidden"', 1)
        html = html.replace('id="dashboard-shell" class="dashboard-container is-hidden"', 'id="dashboard-shell" class="dashboard-container"', 1)
    return HTMLResponse(
        content=html,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0"
        }
    )


@app.get("/api/state")
def get_state():
    return build_dashboard_state()


@app.get("/api/sources", dependencies=[Depends(require_admin_session)])
def get_video_sources():
    """Return authoritative Road 1–Road 4 video source mapping and metadata."""
    with _runtime_lock:
        stopped = is_runtime_stopped()
        stopped_epoch = _stopped_epoch if stopped else 0
        runtime_status = _runtime_status
        pipeline_running = bool(_pipeline and getattr(_pipeline, "is_running", False))
    return {
        "sources": get_active_sources_snapshot(),
        "pipeline_running": pipeline_running,
        "runtime_status": runtime_status,
        "stopped_epoch": stopped_epoch,
        "upload_allowed": stopped,
    }


@app.post("/api/reset_sources", dependencies=[Depends(require_admin_session)])
def reset_video_sources():
    """Reset all 4 road video sources to original defaults while analysis is STOPPED."""
    with _runtime_lock:
        if not is_runtime_stopped():
            raise HTTPException(
                status_code=409,
                detail="Video sources can only be reset while analysis is STOPPED. Click STOP ANALYSIS first.",
            )
        with _sources_lock:
            # Mutate the authoritative dict in place so all references stay synchronized
            _active_sources.clear()
            for k, v in DEFAULT_VIDEO_SOURCES.items():
                _active_sources[k] = dict(v)
            if _pipeline:
                for rid, src in _active_sources.items():
                    if hasattr(_pipeline, "update_video_source"):
                        _pipeline.update_video_source(rid, src["path"])
                    elif hasattr(_pipeline, "video_paths"):
                        _pipeline.video_paths[rid] = src["path"]
            clear_jpeg_cache()
        snapshot = get_active_sources_snapshot()
        epoch = _stopped_epoch
    _notify_sse()
    logger.info("[API] All road video sources reset to original default videos.")
    return {
        "status": "reset",
        "sources": snapshot,
        "pipeline_running": False,
        "runtime_status": "STOPPED",
        "stopped_epoch": epoch,
        "upload_allowed": True,
        "message": "All road video sources reset to original defaults. Click START ANALYSIS to begin."
    }


@app.post("/api/upload/{road_id}", dependencies=[Depends(require_admin_session)])
async def upload_video_for_road(
    road_id: int,
    file: UploadFile = File(...),
    stopped_epoch: Optional[str] = Form(default=None),
):
    """Upload, validate, and atomically register a custom video for Road 1, 2, 3, or 4 while STOPPED."""
    if road_id not in (1, 2, 3, 4):
        raise HTTPException(status_code=400, detail=f"Invalid road_id {road_id}. Must be 1, 2, 3, or 4.")

    client_epoch: Optional[int] = None
    if stopped_epoch is not None and stopped_epoch != "":
        try:
            client_epoch = int(stopped_epoch)
        except ValueError:
            raise HTTPException(
                status_code=409,
                detail="Invalid upload session state. Select the video again while analysis is STOPPED.",
            )

    with _runtime_lock:
        if not is_runtime_stopped():
            raise HTTPException(
                status_code=409,
                detail="Uploads are only allowed while analysis is STOPPED. Click STOP ANALYSIS first.",
            )
        if client_epoch is not None and client_epoch != _stopped_epoch:
            raise HTTPException(
                status_code=409,
                detail="Upload selection was initiated while RUNNING or in an earlier session state. Select the video again while STOPPED.",
            )
        captured_seq = _runtime_transition_seq
        captured_epoch = _stopped_epoch

    if not file or not file.filename:
        raise HTTPException(status_code=400, detail="No file provided or missing filename.")

    raw_filename = os.path.basename(file.filename)
    ext = os.path.splitext(raw_filename)[1].lower()
    allowed_exts = {".mp4", ".avi", ".mov", ".mkv"}
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed extensions: {', '.join(sorted(allowed_exts))}"
        )

    safe_name = "".join(c for c in raw_filename if c.isalnum() or c in "._-").strip()
    if not safe_name or safe_name in (".", ".."):
        safe_name = f"video_{road_id}{ext}"

    # Dedicated custom upload directory — NEVER overwrites default videos
    timestamp_ms = int(time.time() * 1000)
    dest_filename = f"road_{road_id}_{timestamp_ms}_{safe_name}"
    upload_root = os.path.abspath(CUSTOM_UPLOAD_DIR)
    os.makedirs(upload_root, exist_ok=True)
    dest_path = os.path.abspath(os.path.join(upload_root, dest_filename))
    if not dest_path.startswith(upload_root + os.sep):
        raise HTTPException(status_code=400, detail="Invalid upload destination path.")

    max_upload_mb = max(1, int(os.environ.get("UVH_MAX_UPLOAD_MB", "500")))
    max_upload_bytes = max_upload_mb * 1024 * 1024

    total_bytes = 0
    tmp_path: Optional[str] = None
    cap = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            delete=False,
            prefix=f".tmp_r{road_id}_",
            suffix=ext,
            dir=upload_root,
        ) as buffer:
            tmp_path = os.path.abspath(buffer.name)
            while True:
                if not is_runtime_stopped() or _runtime_transition_seq != captured_seq:
                    raise HTTPException(
                        status_code=409,
                        detail="Analysis state changed during upload. Uploads are only allowed while continuously STOPPED.",
                    )
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video file exceeds maximum allowed size ({max_upload_mb} MB).",
                    )
                buffer.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Empty video file rejected (0 bytes).")

        # Validate staged temp file with OpenCV decode BEFORE touching live registry
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Corrupt video: OpenCV cannot open video stream.")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if total_frames <= 0 or width <= 0 or height <= 0 or not math.isfinite(fps) or fps <= 0:
            raise HTTPException(status_code=400, detail="Corrupt or invalid video: Missing frames or invalid dimensions/framerate.")

        ret, test_frame = cap.read()
        if not ret or test_frame is None or test_frame.size == 0:
            raise HTTPException(status_code=400, detail="Corrupt video: Failed to decode first video frame.")
        cap.release()
        cap = None

        duration_s = round(total_frames / fps, 2)

        # Recheck runtime STOPPED + transition sequence under lock, then swap atomically
        with _runtime_lock:
            if (
                not is_runtime_stopped()
                or _runtime_transition_seq != captured_seq
                or _stopped_epoch != captured_epoch
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Runtime state changed before upload finished. Upload cancelled cleanly.",
                )
            with _sources_lock:
                os.replace(tmp_path, dest_path)
                tmp_path = None
                _active_sources[road_id] = {
                    "path": dest_path,
                    "filename": safe_name,
                    "custom": True,
                    "resolution": f"{width}x{height}",
                    "fps": round(fps, 2),
                    "duration": duration_s,
                    "total_frames": total_frames,
                    "size_bytes": total_bytes,
                }
                if _pipeline is not None:
                    if hasattr(_pipeline, "update_video_source"):
                        _pipeline.update_video_source(road_id, dest_path)
                    elif hasattr(_pipeline, "video_paths"):
                        _pipeline.video_paths[road_id] = dest_path
                clear_jpeg_cache(road_id)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[API] Failed processing upload for Road %d: %s", road_id, e)
        raise HTTPException(status_code=500, detail="Failed to store uploaded video file.")
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    _notify_sse()
    logger.info(
        f"[API] Road {road_id} custom video uploaded: {safe_name} ({width}x{height} @ {fps:.1f}fps, {duration_s}s)"
    )

    return {
        "status": "success",
        "road_id": road_id,
        "filename": safe_name,
        "saved_path": dest_path,
        "resolution": f"{width}x{height}",
        "fps": round(fps, 2),
        "duration": duration_s,
        "total_frames": total_frames,
        "custom": True,
        "pipeline_running": False,
        "stopped_epoch": captured_epoch,
        "upload_allowed": True,
        "message": f"Road {road_id} video '{safe_name}' uploaded and validated successfully. Click START ANALYSIS to begin processing."
    }


@app.post("/api/start", dependencies=[Depends(require_admin_session)])
def start_analysis():
    logger.info("[API] Received /api/start command")
    with _runtime_lock:
        if _runtime_start_fn is not None:
            try:
                result = _runtime_start_fn()
                _notify_sse()
                return result
            except Exception as e:
                logger.exception("[API] /api/start failed: %s", e)
                set_runtime_status("ERROR", str(e))
                _notify_sse()
                return JSONResponse(
                    status_code=500,
                    content={
                        "status": "error",
                        "runtime_status": "ERROR",
                        "application_mode": _application_mode,
                        "running": False,
                        "detail": str(e),
                    },
                )

        # Fallback path when a pipeline was injected directly (e.g. unit tests)
        if _pipeline and getattr(_pipeline, "is_running", False):
            set_runtime_status("RUNNING", None)
            _notify_sse()
            return {
                "status": "already_running",
                "runtime_status": "RUNNING",
                "application_mode": _application_mode,
                "running": True,
                "sources": {r: _active_sources[r]["filename"] for r in _active_sources},
            }

        if _decision_store:
            _decision_store.clear()
        if _signal_controller:
            _signal_controller._current_phase_is_emergency = False
            _signal_controller._emergency_preemption = False
            if hasattr(_signal_controller, "_emergency_preemption_latched"):
                _signal_controller._emergency_preemption_latched = False
        if _pipeline:
            sources_snapshot = get_active_sources_snapshot()
            for rid, src in sources_snapshot.items():
                if hasattr(_pipeline, "update_video_source"):
                    _pipeline.update_video_source(rid, src["path"])
                elif hasattr(_pipeline, "video_paths"):
                    _pipeline.video_paths[rid] = src["path"]
            clear_jpeg_cache()
            _pipeline.start()
            running = bool(getattr(_pipeline, "is_running", False))
            set_runtime_status("RUNNING" if running else "ERROR", None if running else "Pipeline failed to start")
            _notify_sse()
            logger.info("[API] VideoPipeline started by /api/start with sources: %s", {r: sources_snapshot[r]["filename"] for r in sources_snapshot})
            return {
                "status": "started" if running else "error",
                "runtime_status": _runtime_status,
                "application_mode": _application_mode,
                "running": running,
                "sources": {r: sources_snapshot[r]["filename"] for r in sources_snapshot},
            }
        set_runtime_status("ERROR", "Runtime pipeline is not configured")
        _notify_sse()
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "runtime_status": "ERROR",
                "application_mode": _application_mode,
                "running": False,
                "detail": "Runtime pipeline is not configured",
            },
        )


@app.post("/api/stop", dependencies=[Depends(require_admin_session)])
def stop_analysis():
    logger.info("[API] Received /api/stop command")
    with _runtime_lock:
        if _runtime_stop_fn is not None:
            result = _runtime_stop_fn()
            _notify_sse()
            return result

        if _pipeline and getattr(_pipeline, "is_running", False):
            set_runtime_status("STOPPING", None)
            _pipeline.stop()
            logger.info("[API] VideoPipeline stopped by /api/stop")
        if _decision_store:
            _decision_store.clear()
        if _signal_controller:
            _signal_controller._current_phase_is_emergency = False
            _signal_controller._emergency_preemption = False
            if hasattr(_signal_controller, "_emergency_preemption_latched"):
                _signal_controller._emergency_preemption_latched = False
        clear_jpeg_cache()
        set_runtime_status("STOPPED", None)
        _notify_sse()
        return {
            "status": "stopped",
            "runtime_status": "STOPPED",
            "application_mode": _application_mode,
            "running": bool(getattr(_pipeline, "is_running", False)) if _pipeline else False,
            "stopped_epoch": get_runtime_stopped_epoch(),
            "upload_allowed": is_runtime_stopped(),
        }

_jpeg_cache: dict[int, dict] = {}
_jpeg_cache_locks: dict[int, threading.Lock] = {r: threading.Lock() for r in (1, 2, 3, 4)}
_DEFAULT_JPEG_QUALITY = max(30, min(95, int(os.environ.get("UVH_JPEG_QUALITY", "75"))))


def clear_jpeg_cache(road_id: Optional[int] = None) -> None:
    """Drop cached encoded JPEGs when switching video sources or restarting playback."""
    roads = (road_id,) if road_id in (1, 2, 3, 4) else (1, 2, 3, 4)
    for rid in roads:
        lock = _jpeg_cache_locks.setdefault(rid, threading.Lock())
        with lock:
            _jpeg_cache.pop(rid, None)


def _draw_and_encode_jpeg(frame, tracks, emergencies, source_res=None, quality: int = _DEFAULT_JPEG_QUALITY):
    from schemas.contracts import get_vehicle_category_name, get_emergency_display_name

    out_frame = frame.copy()
    h, w = out_frame.shape[:2]

    # Coordinate scaling factor if display frame was downscaled (e.g. 4K Road 2)
    sx = 1.0
    sy = 1.0
    if source_res and len(source_res) == 2:
        src_w, src_h = source_res
        if src_w > 0 and src_h > 0:
            sx = w / float(src_w)
            sy = h / float(src_h)

    for t in tracks:
        if hasattr(t, 'bbox') and len(t.bbox) == 4:
            x1, y1, x2, y2 = t.bbox
            bx1, by1 = int(x1 * sx), int(y1 * sy)
            bx2, by2 = int(x2 * sx), int(y2 * sy)
            cv2.rectangle(out_frame, (bx1, by1), (bx2, by2), (0, 255, 128), 2)
            v_class = get_vehicle_category_name(getattr(t, "category_id", 0))
            label = f"#{t.track_id} {v_class}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(out_frame, (bx1, max(0, by1 - th - 6)), (bx1 + tw + 4, max(th + 6, by1)), (0, 180, 80), -1)
            cv2.putText(out_frame, label, (bx1 + 2, max(th, by1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

    for e in emergencies:
        if hasattr(e, 'bbox') and e.bbox and len(e.bbox) == 4:
            x1, y1, x2, y2 = e.bbox
            bx1, by1 = int(x1 * sx), int(y1 * sy)
            bx2, by2 = int(x2 * sx), int(y2 * sy)
            cv2.rectangle(out_frame, (bx1, by1), (bx2, by2), (0, 0, 255), 3)
            v_name = get_emergency_display_name(getattr(e, "category_id", 100))
            conf_val = getattr(e, "confidence", 0.0)
            label = f"EMG:{e.track_id} {v_name} ({conf_val:.2f})"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(out_frame, (bx1, max(0, by1 - th - 6)), (bx1 + tw + 4, max(th + 6, by1)), (0, 0, 220), -1)
            cv2.putText(out_frame, label, (bx1 + 2, max(th, by1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

    ret, buffer = cv2.imencode('.jpg', out_frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buffer.tobytes() if ret else None


def get_cached_encoded_jpeg(pipe, road_id: int, frame_seq: int, frame, tracks, emergencies, source_res) -> Optional[bytes]:
    """Encode each new frame at most once per road and reuse cached JPEG across clients."""
    lock = _jpeg_cache_locks.setdefault(road_id, threading.Lock())
    t_id = id(tracks)
    e_id = id(emergencies)
    with lock:
        cached = _jpeg_cache.get(road_id)
        if (
            cached is not None
            and cached["seq"] == frame_seq
            and cached["tracks_id"] == t_id
            and cached["emg_id"] == e_id
        ):
            return cached["bytes"]
        jpeg_bytes = _draw_and_encode_jpeg(frame, tracks, emergencies, source_res, quality=_DEFAULT_JPEG_QUALITY)
        if jpeg_bytes:
            _jpeg_cache[road_id] = {
                "seq": frame_seq,
                "tracks_id": t_id,
                "emg_id": e_id,
                "bytes": jpeg_bytes,
            }
        return jpeg_bytes


def _encode_placeholder_jpeg(road_id: int, message: str) -> Optional[bytes]:
    import numpy as np

    out_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(
        out_frame,
        f"ROAD {road_id}",
        (240, 155),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out_frame,
        message,
        (110, 205),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (180, 180, 180),
        2,
        cv2.LINE_AA,
    )
    ret, buffer = cv2.imencode('.jpg', out_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return buffer.tobytes() if ret else None


@app.get("/api/video/{road_id}", dependencies=[Depends(require_admin_session)])
async def video_feed_road(road_id: int, request: Request):
    if road_id not in (1, 2, 3, 4):
        raise HTTPException(status_code=404, detail=f"Invalid road_id {road_id}. Must be 1, 2, 3, or 4.")

    async def frame_generator():
        last_frame_seq = None
        if "UVH_MJPEG_MAX_FPS" in os.environ:
            max_fps = float(os.environ["UVH_MJPEG_MAX_FPS"])
        elif road_id == 2:
            max_fps = float(os.environ.get("UVH_MJPEG_MAX_FPS_ROAD2", "24.0"))
        else:
            max_fps = float(os.environ.get("UVH_MJPEG_MAX_FPS_OTHER", "15.0"))
        min_frame_interval = (1.0 / max_fps) if max_fps > 0 else 0.0
        last_sent_ts = 0.0

        while True:
            if await request.is_disconnected() or not is_authenticated_request(request):
                break

            pipe = _pipeline
            is_running = bool(pipe and getattr(pipe, "is_running", False))
            if not pipe or not is_running:
                msg = "Starting stream..." if _runtime_status == "STARTING" else "IDLE - Click START ANALYSIS"
                jpeg_bytes = await asyncio.to_thread(_encode_placeholder_jpeg, road_id, msg)
                if jpeg_bytes:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + jpeg_bytes + b'\r\n')
                last_frame_seq = None
                await asyncio.sleep(0.25)
                continue

            # Poll display_seq to detect newly available decoded playback frame
            frame_seq = getattr(pipe, "display_seq", {}).get(road_id, 0)
            if frame_seq == last_frame_seq:
                await asyncio.sleep(0.005)
                continue

            if min_frame_interval > 0.0:
                since_last = time.monotonic() - last_sent_ts
                if since_last < min_frame_interval:
                    await asyncio.sleep(min_frame_interval - since_last)
                    continue

            frame = getattr(pipe, "display_frames", {}).get(road_id)
            if frame is None:
                jpeg_bytes = await asyncio.to_thread(_encode_placeholder_jpeg, road_id, "Waiting for frame...")
                if jpeg_bytes:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + jpeg_bytes + b'\r\n')
                await asyncio.sleep(0.1)
                continue

            last_frame_seq = frame_seq

            tracks = getattr(pipe, "latest_tracks", {}).get(road_id, [])
            emergencies = getattr(pipe, "latest_emergencies", {}).get(road_id, [])
            source_res = getattr(pipe, "source_resolutions", {}).get(road_id)

            frame_t0 = time.monotonic()
            jpeg_bytes = await asyncio.to_thread(
                get_cached_encoded_jpeg, pipe, road_id, frame_seq, frame, tracks, emergencies, source_res
            )
            if jpeg_bytes:
                last_sent_ts = frame_t0
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + jpeg_bytes + b'\r\n')

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/video_old", dependencies=[Depends(require_admin_session)])
async def video_feed():
    """MJPEG stream with overlays using latest pipeline state."""
    if not _pipeline:
        return {"error": "Pipeline not injected"}

    async def frame_generator():
        while True:
            # Check if pipeline has frame
            frame = getattr(_pipeline, "latest_frame", None)
            if frame is not None:
                # Copy frame for drawing
                out_frame = frame.copy()
                
                # Draw tracks
                tracks = getattr(_pipeline, "latest_tracks", [])
                for t in tracks:
                    if hasattr(t, 'bbox') and len(t.bbox) == 4:
                        x1, y1, x2, y2 = map(int, t.bbox)
                        cv2.rectangle(out_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        label = f"T:{t.track_id} R:{t.road_id}"
                        cv2.putText(out_frame, label, (x1, max(0, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                        
                # Draw emergencies
                emergencies = getattr(_pipeline, "latest_emergencies", [])
                for e in emergencies:
                    # e is EmergencyEvent; check if it has bbox
                    if hasattr(e, 'bbox') and e.bbox and len(e.bbox) == 4:
                        x1, y1, x2, y2 = map(int, e.bbox)
                        cv2.rectangle(out_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                        label = f"EMG:{e.track_id}"
                        cv2.putText(out_frame, label, (x1, max(0, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                
                # Draw mismatched warning if applicable
                health_snap = _health_monitor.get_snapshot()
                if "roi_mismatch" in health_snap.degraded_reasons:
                    cv2.putText(out_frame, "ROI MISMATCH (DEGRADED)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,165,255), 3)

                ret, buffer = cv2.imencode('.jpg', out_frame)
                if ret:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            await asyncio.sleep(0.1)

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/stream", dependencies=[Depends(require_admin_session)])
async def state_stream(request: Request):
    """Server-Sent Events endpoint for real-time dashboard updates.

    Uses the race-free check-clear-recheck pattern with a monotonic revision
    counter so that cross-thread publications in ANY of the 5 race windows
    (before clear, after clear, between check and wait, during yield, during burst)
    are never silently dropped.

    Pattern:
        last_revision = store.current_revision
        loop:
            ev.clear()
            if store.current_revision != last_revision:
                # Publication arrived — read & yield immediately without waiting
                ...
                continue
            await wait_for(ev.wait(), timeout=0.1)   # sleep until woken or timeout
    """
    async def event_generator():
        loop = asyncio.get_running_loop()
        wakeup_event = asyncio.Event()
        store = _decision_store
        if store is not None and hasattr(store, "register_sse_listener"):
            store.register_sse_listener(loop, wakeup_event)
        last_revision = store.current_revision if store is not None else 0
        try:
            while True:
                if await request.is_disconnected() or not is_authenticated_request(request):
                    break

                # --- Race-free check-clear-recheck pattern (B3) ---
                # Step 1: clear the event BEFORE reading the revision so any
                # concurrent publication between clear() and the revision check
                # either (a) set ev before we cleared it — we re-detect via
                # revision mismatch — or (b) sets ev after we cleared it, so
                # ev.wait() wakes immediately.
                wakeup_event.clear()

                # Step 2: check revision. If changed since last yield, don't wait.
                current_rev = store.current_revision if store is not None else 0
                if current_rev == last_revision:
                    # No new publication since last yield — sleep until woken.
                    try:
                        await asyncio.wait_for(wakeup_event.wait(), timeout=0.1)
                    except asyncio.TimeoutError:
                        pass

                # Step 3: read & yield the latest snapshot regardless of how we woke.
                last_revision = current_rev
                state = build_dashboard_state()
                yield {
                    "event": "update",
                    "data": json.dumps(state)
                }
        finally:
            if store is not None and hasattr(store, "unregister_sse_listener"):
                store.unregister_sse_listener(loop, wakeup_event)

    return EventSourceResponse(event_generator())
