# UVH-26 System Architecture

This document describes the verified runtime architecture implemented across `dashboard/`, `control/`, `detection/`, `tracking/`, `decision/`, `backend-api/`, `analytics/`, `system_health/`, and `configs/`.

---

## 1. End-to-End Data Flow

```mermaid
flowchart TD
    UI["Browser Control-Room UI (dashboard/static/)"] -->|POST /api/auth/login| AUTH["Auth & SessionManager (dashboard/auth.py)"]
    UI -->|POST /api/start, /api/stop, /api/upload| API["FastAPI App & CSRF/Security Middleware (dashboard/api.py)"]
    API -->|EventSource /api/stream| UI
    API -->|MJPEG /api/video/1..4| UI
    API -->|controls| RT["DashboardRuntime (dashboard/server.py)"]
    RT --> VP["VideoPipeline (control/video_pipeline.py)"]

    subgraph Decoders["4 Independent Decoder Threads"]
        V1["Road 1..4 Video Files"] --> CAP["cv2.VideoCapture + 4K Road 2 Stride/Resize"]
        CAP --> BUF["LatestFrameBuffer (capacity=2)"]
        CAP --> DISP["display_frames + display_seq"]
    end

    BUF --> SCHED["4-Tier Asymmetric Scheduler (_select_next_road)"]
    SCHED --> DET["DualInferenceDetector (detection/dual.py)"]
    DET -->|Traffic cat < 100| SORT["SORTTracker + ROI RoadMetrics (tracking/, backend-api/)"]
    DET -->|Emergency cat 100..102 + geom <= 0.99| EMTRK["EmergencyTracker (3-of-5 window)"]

    SORT --> LOAD["RoadLoadEngine & FairnessScheduler (decision/)"]
    EMTRK --> EMMGR["EmergencyManager (decision/)"]
    LOAD --> DS["DecisionStore (TTL + SSE wakeup)"]
    EMMGR --> DS

    DS --> LOOP["ControlLoop 20 Hz (control/main_loop.py)"]
    HM["HealthMonitor (system_health/)"] --> LOOP
    LOOP --> FSM["SignalStateMachine (G -> Y -> AR -> G)"]
    LOOP --> ALOG["AnalyticsLogger -> SQLite (analytics/)"]
    DISP --> API
    DS --> API
    FSM --> API
```

---

## 2. Backend & Web Layer (`dashboard/`)

### 2.1 `dashboard/server.py` (`DashboardRuntime`)
- Attaches FastAPI lifespan context (`_dashboard_lifespan`) that initializes shared services (`RealtimeClock`, `HealthMonitor`, `DecisionStore`, `SignalStateMachine`, `RuntimeController`) in `STOPPED` idle state **without auto-starting video inference**.
- Cleans up forbidden `UVH_DISABLE_AUTH` environment variables if started outside `pytest`.
- Uses **single-worker execution** (`workers=1`) because active sessions, `VideoPipeline`, `DecisionStore`, `SignalStateMachine`, and JPEG frame caches reside in process memory.
- On `shutdown()`, calls `stop()`, flushes and stops `AnalyticsLogger`, clears `session_manager`, and notifies waiting SSE generators.

### 2.2 `dashboard/auth.py`
- Requires `UVH_ADMIN_USER`, `UVH_ADMIN_PASSWORD`, and `UVH_SESSION_SECRET`; fails closed if any variable is empty or whitespace.
- Verifies username and password via SHA-256 digests and constant-time `hmac.compare_digest`.
- Issues `secrets.token_urlsafe(32)` session IDs signed with HMAC-SHA256 (`uvh_session` cookie: `HttpOnly`, `SameSite=Lax`, `Max-Age=28800`, `Secure` on HTTPS or `X-Forwarded-Proto: https`).
- Enforces server-side expiration (`SESSION_TTL_SEC = 28800`) and immediate revocation via `SessionManager.invalidate_token()` on `POST /api/auth/logout`.
- Includes `LoginRateLimiter` (sliding window: `10` failures in `60s` per client IP triggers HTTP `429` with `Retry-After`) and `_is_pytest_process()` so `UVH_DISABLE_AUTH=1` can never disable authentication outside an active `pytest` execution.

### 2.3 `dashboard/api.py`
- **Public routes:** `GET /` (renders Login when unauthenticated, reveals `#dashboard-shell` when authenticated), `GET /static/...`, `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/session`, and `GET /api/state` (read-only snapshot for monitoring/healthcheck compatibility).
- **Protected routes (`Depends(require_admin_session)`):** `GET /api/sources`, `POST /api/reset_sources`, `POST /api/upload/{road_id}`, `POST /api/start`, `POST /api/stop`, `GET /api/video/{road_id}`, `GET /api/video_old`, and `GET /api/stream`. Query-string tokens are ignored.
- **Security middleware:** Sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: same-origin`, `Permissions-Policy`, `Cache-Control: no-store` on `/api/auth/*`, and blocks cross-origin `Origin`/`Referer` requests on `POST`/`PUT`/`PATCH`/`DELETE` with HTTP `403`.
- **Upload validation:** Restricts extensions to `.mp4`, `.avi`, `.mov`, `.mkv`, enforces `UVH_MAX_UPLOAD_MB` (default `500` MB -> HTTP `413`), guards destination paths within `uploads/custom/`, and validates OpenCV metadata + first-frame decode before accepting the video.
- **SSE & MJPEG Streaming:**
  - `/api/stream` uses a monotonic-revision check-clear-recheck pattern (`DecisionStore.register_sse_listener`) so cross-thread state/emergency updates trigger immediate push delivery without missed wakeups.
  - `/api/video/{road_id}` uses `get_cached_encoded_jpeg()` (encodes each new `(seq, tracks_id, emg_id)` once per road) and caps frame rates (`24 FPS` default for Road 2, `15 FPS` default for Roads 1/3/4). Both streaming generators exit cleanly if `is_disconnected()` or authentication expires.

---

## 3. Frontend Architecture (`dashboard/static/`)

- Rendered with local/system fonts and `tabular-nums` dark enterprise theme (`#0b1120` base, `#111827` primary panel, `#162032` secondary panel).
- Four-road camera grid uses `object-fit: contain` inside responsive 2×2 tiles; below `1480px` (e.g., `1366 × 768`), `.upload-grid` and `.system-health-grid` adapt to 2-column grids to prevent horizontal card clipping.
- Browser HTTP/1.1 connection pool protection (`script.js`): browsers limit HTTP/1.1 connections to 6 per origin (`4 MJPEG + 1 SSE = 5`), so `detachVideoStreams()` tears down active camera `<img>` connections **before** `POST /api/start` and `POST /api/stop`, and both `detachVideoStreams()` + `closeSSE()` run before `POST /api/auth/logout` and on `beforeunload`.

---

## 4. Video Processing, Detection, Tracking & Control

- **Decoders & Buffers (`control/video_pipeline.py`):** Four threads decode prerecorded feeds paced at source FPS (`25`, `50`, `29.94`, `60`). Road 2 (`3840×2160 @ 50 FPS`) uses `decode_stride=2` with `cap.grab()`/`cap.retrieve()` and resizes display frames to `960×540` while sending full-resolution frames to AI inference. Each road writes into a `LatestFrameBuffer(capacity=2)` that drops oldest unconsumed frames rather than stalling playback.
- **4-Tier Scheduler (`_select_next_road`):**
  1. **Bootstrap:** Initial turn for every unserved ready road.
  2. **Tier 0:** Hard starvation ceiling `>= 1.20s`.
  3. **Tier 1:** Emergency candidate burst (`< 3` consecutive turns while unconfirmed track or candidate road active).
  4. **Tier 2:** Ordinary starvation prevention `>= 0.80s`.
  5. **Tier 3:** Fair least-recently-served round-robin (normal consecutive cap `< 2`).
- **Dual ONNX Engine (`detection/dual.py`):**
  - Shared single-pass `[1, 3, 416, 416]` `float32` letterbox preprocessing (fill `114`, `[0.0, 1.0]` scale).
  - Direct ONNX Runtime (`CPUExecutionProvider`), with `torch.set_num_threads(4)` and `cv2.setNumThreads(1)` to avoid CPU thread-pool thrashing.
  - Traffic model `UVH-26-MV-YOLOv11-S.onnx` (`conf >= 0.25`) runs at `traffic_cadence` (default `4` via `server.py`/`run_dashboard.ps1`, skipping when emergency burst skips traffic); Emergency model `best.onnx` (`conf >= 0.60`, hint `>= 0.15`) runs every inference turn.
  - Geometry guard `is_valid_emergency_geometry()` rejects malformed, zero-area, non-finite, or oversized boxes (`area_ratio > 0.99`, `MAX_EMERGENCY_BOX_AREA_RATIO`) before tracker or candidate activation.
- **Tracking & Assignment (`backend-api/process_worker.py`, `tracking/`):**
  - Category IDs `< 100` go to `SORTTracker` (Kalman + Hungarian matching) and `assign_road` using ROI polygons in [configs/roads.yaml](../configs/roads.yaml), producing counts, PCE load, queue length, waiting time, density, and uncalibrated pixel velocity (`px/frame`).
  - Category IDs `100..102` go to per-road `EmergencyTracker` (`3-of-5` sliding window, IoU `> 0.30`), emitting `APPROACHING`, `CROSSED`, and `CLEARED` events.
- **Decision & Signal FSM (`decision/`, `control/`):**
  - `FairnessScheduler(round_robin=True)` rotates normal green grants cleanly across all four roads (`ROAD_1 -> ROAD_2 -> ROAD_3 -> ROAD_4`), while `EmergencyManager` overrides priority when valid `APPROACHING` emergency events are active.
  - `control_loop()` ticks at `20 Hz`, checks `HealthMonitor.get_snapshot()`, updates `SignalStateMachine` (`GREEN` `15.0s` normal / `30.0s` emergency max, mandatory `YELLOW 3.0s` + `ALL_RED_CLEARANCE 2.0s`, preemption latch across clearance, or `FLASHING_RED_FAILSAFE` on `OFFLINE`), and forwards snapshots/transitions to `AnalyticsLogger` (`data/analytics.db`).
