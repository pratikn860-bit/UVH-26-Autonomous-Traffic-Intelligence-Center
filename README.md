# UVH-26 Autonomous Traffic Intelligence Center

**UVH-26 Autonomous Traffic Intelligence Center** is a four-road intelligent traffic-monitoring, emergency vehicle detection, temporal confirmation, and safety-interlocked signal-preemption **research and demonstration prototype** built on the UVH-26 dataset and models (AIM@IISc).

> [!WARNING]
> **Research & Demonstration Prototype Only:** UVH-26 processes prerecorded multi-road video streams on CPU via ONNX Runtime. It is **not** certified for physical control of real-world traffic signals, roadside hardware, or emergency-dispatch infrastructure. See [docs/SAFETY_AND_LIMITATIONS.md](docs/SAFETY_AND_LIMITATIONS.md).

---

## Key Features

- **Four-Road Video Processing:** Independent decoder threads (`uploads/road1.mp4`–`road4.mp4` or uploaded custom `.mp4`/`.avi`/`.mov`/`.mkv` videos) feeding bounded `LatestFrameBuffer(capacity=2)` queues, with 4K Road 2 decode striding and `960x540` display downscaling for smooth MJPEG streaming.
- **Dual ONNX Runtime Inference (`CPUExecutionProvider`):**
  - **Traffic Detection:** `UVH-26-MV-YOLOv11-S.onnx` (default runtime `UVH_TRAFFIC_CADENCE=4`).
  - **Emergency Detection:** `weights/emergency/best.onnx` (every frame cadence `1`: `100` Ambulance, `101` Fire Engine, `102` Police Vehicle) guarded by `MAX_EMERGENCY_BOX_AREA_RATIO = 0.99`.
- **4-Tier Asymmetric Scheduler & Fairness:** Starvation-bounded inference scheduling plus deterministic 4-road round-robin rotation (`FairnessScheduler`) in normal traffic.
- **Temporal Confirmation & Preemption Safety:** `EmergencyTracker` (`3-of-5` hits, confidence `>= 0.60`, IoU `> 0.30`) and `SignalStateMachine` (`GREEN`, `YELLOW >= 3.0s`, `ALL_RED_CLEARANCE >= 2.0s`, `FLASHING_RED_FAILSAFE`) with emergency preemption latching.
- **Authenticated Enterprise Control-Room Dashboard:** Dark control-room UI gated by fail-closed server-side Administrator login, `HttpOnly` HMAC-signed session cookies (`28,800s` expiry), immediate server-side logout revocation, CSRF origin check, login brute-force throttling, live 4-way MJPEG streams (`/api/video/1..4`), and Server-Sent Events (`/api/stream`).

---

## Architecture & Repository Layout

```text
.
├── dashboard/              # FastAPI API, auth/session manager, Uvicorn entrypoint & static UI
├── control/                # VideoPipeline decoders, 4-tier scheduler, DecisionStore, SignalFSM, 20 Hz loop
├── detection/              # DualInferenceDetector (ONNX Runtime + vectorized OpenCV NMS) & factory
├── tracking/               # SORT tracker, ROI road assignment & 3-of-5 EmergencyTracker + EmergencyManager
├── decision/               # Road load scoring & FairnessScheduler
├── analytics/              # Async SQLite batch writer (data/analytics.db)
├── system_health/          # HealthMonitor & SystemMode state evaluation
├── schemas/                # Typed contracts & canonical class mappings
├── backend-api/            # Per-stream ProcessWorker wiring detectors to trackers
├── configs/                # YAML configurations & constants (roads, models, timing, health, control)
├── scripts/                # Asset integrity verification (verify_assets.py)
├── tests/                  # Automated pytest suite & Step 15/16 security tests
├── docs/                   # Architecture, deployment, troubleshooting & safety documentation
├── uploads/                # External prerecorded videos (road1..road4.mp4, uploads/custom/)
├── weights/                # External ONNX & PyTorch weights
├── .env.example            # Placeholder environment template (never store real secrets here)
├── run_dashboard.ps1       # Windows PowerShell preflight + dashboard launcher
├── Dockerfile              # Non-root Python 3.11 container image
├── docker-compose.yml      # Docker Compose deployment definition
├── requirements.txt        # Unpinned compatible dependency specification
└── requirements-lock.txt   # Verified dependency lock
```

- Detailed architecture & data flow: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Local & Docker deployment guide: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
- Troubleshooting guide: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)
- Safety & limitations disclosures: [docs/SAFETY_AND_LIMITATIONS.md](docs/SAFETY_AND_LIMITATIONS.md)

---

## Requirements

- **OS:** Windows 10/11 (x64) or Linux (x64)
- **Python:** Python 3.11–3.14 (verified locally on **Python 3.14.0**; container uses **Python 3.11-slim**)
- **CPU & RAM:** 4+ physical CPU cores and 4 GB+ RAM recommended (CPU ONNX inference across 4 concurrent streams)
- **External Assets:** Required `.mp4` videos and `.onnx`/`.pt` weights listed in [ASSET_MANIFEST.json](ASSET_MANIFEST.json) (see [ASSET_SETUP.md](ASSET_SETUP.md))

---

## Installation & Setup

1. **Create and activate a Python virtual environment:**
   ```powershell
   # Windows PowerShell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements-lock.txt
   ```
   ```bash
   # Linux / macOS
   python3 -m venv .venv && source .venv/bin/activate
   python -m pip install --upgrade pip
   pip install -r requirements-lock.txt
   ```

2. **Provision and verify required external assets (`uploads/` & `weights/`):**
   ```powershell
   python scripts/verify_assets.py
   ```
   All 7 manifest entries (`road1.mp4`–`road4.mp4`, `UVH-26-MV-YOLOv11-S.onnx`, `best.onnx`, `best.pt`) must report `[OK]`.

3. **Configure administrator authentication environment variables (fail-closed):**
   Copy [.env.example](.env.example) for local reference and set strong credentials in your shell or `.env` (never use placeholders or default credentials):
   ```powershell
   $env:UVH_ADMIN_USER = "<your-admin-username>"
   $env:UVH_ADMIN_PASSWORD = "<your-strong-password>"
   $env:UVH_SESSION_SECRET = [Convert]::ToBase64String([System.Security.Cryptography.RandomNumberGenerator]::GetBytes(32))
   ```

---

## Startup, Operation & Shutdown

### Start the Dashboard
**Recommended on Windows PowerShell:**
```powershell
.\run_dashboard.ps1
```
**Cross-platform direct Uvicorn command (must run with single worker):**
```powershell
python -m uvicorn dashboard.server:app --host 127.0.0.1 --port 8000 --workers 1
```
Default access is bound to **`http://127.0.0.1:8000`**.

### Using the Dashboard
1. Open `http://127.0.0.1:8000` and authenticate on the **Admin Login** screen.
2. Click **▶ START ANALYSIS** (`POST /api/start`) to launch all 4 decoders, dual ONNX inference, tracking, signal control, MJPEG camera tiles, and live SSE updates.
3. Optionally upload custom videos per road via **SELECT VIDEO** (`POST /api/upload/{road_id}`) or restore defaults with **RESET ALL TO DEFAULT VIDEOS**.
4. Click **■ STOP ANALYSIS** (`POST /api/stop`) to halt processing cleanly while keeping the dashboard responsive.
5. Click **LOGOUT** (`POST /api/auth/logout`) to revoke the active server-side session immediately.

### Clean Shutdown
Stop analysis in the dashboard (**■ STOP ANALYSIS**) and press `Ctrl+C` in the Uvicorn terminal. `DashboardRuntime.shutdown()` stops all decoder/inference/control threads, releases OpenCV capture handles, flushes and stops the SQLite `AnalyticsLogger`, clears active sessions, and wakes SSE listeners.

---

## Testing

```powershell
# Full regression & security test suite
python -m pytest tests -q

# External asset SHA-256 verification
python scripts/verify_assets.py
```

Historical audit reports and exploratory scripts in `audit/`, `benchmarks/`, and `scratch/` are preserved for research traceability and are not required for normal dashboard operation.

---

## Attribution & License

Built on the **UVH-26 dataset and detection models** by **AIM@IISc** ([arXiv:2511.02563](https://arxiv.org/abs/2511.02563), [Hugging Face Dataset](https://huggingface.co/datasets/iisc-aim/UVH-26)). Licensed under **Apache License 2.0** (with `ultralytics` dependency subject to **GNU AGPL-3.0**).
