# UVH-26 Deployment Guide

This guide covers reproducible installation, administrator configuration, local Windows deployment, Docker deployment, optional secured LAN exposure, shutdown, and backup recovery.

---

## 1. Python Environment & Dependencies

- **Supported Local Python:** Python 3.11–3.14 (verified locally on **Python 3.14.0** using `$env:LOCALAPPDATA\UVH26\venv314\Scripts\python.exe`).
- **Docker Container Base:** `python:3.11-slim`.
- **Dependency Files:**
  - [requirements-lock.txt](../requirements-lock.txt) — pinned exact versions used for verified reproduction.
  - [requirements.txt](../requirements.txt) — compatible range constraints (includes `python-multipart` required by FastAPI uploads).

### Clean Virtual Environment Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
```

### Clean Virtual Environment Setup (Linux / macOS)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
```

---

## 2. External Asset Provisioning

Large video files and ONNX/PyTorch weights are gitignored and tracked via SHA-256 checksums in [ASSET_MANIFEST.json](../ASSET_MANIFEST.json) and [ASSET_SETUP.md](../ASSET_SETUP.md):

1. Place `road1.mp4`–`road4.mp4` into `uploads/`.
2. Place `UVH-26-MV-YOLOv11-S.onnx` into `weights/YOLOv11-S/`.
3. Place `best.onnx` and `best.pt` into `weights/emergency/`.
4. Verify hashes before starting:
   ```powershell
   python scripts/verify_assets.py
   ```

---

## 3. Environment & Administrator Credential Setup

Authentication **fails closed**: the server and launcher refuse placeholder values (`change_me`, `replace_with_generated_random_secret`), short session secrets (`< 16` chars in `run_dashboard.ps1`), or missing variables.

1. Use [.env.example](../.env.example) as a reference template (create `.env` only if supplying variables to Docker Compose; `.gitignore` and `.dockerignore` exclude `.env` from Git commits and Docker image builds).
2. Generate credentials in PowerShell:
   ```powershell
   $env:UVH_ADMIN_USER = "traffic_admin"
   $env:UVH_ADMIN_PASSWORD = "<strong-unique-password>"
   $env:UVH_SESSION_SECRET = [Convert]::ToBase64String([System.Security.Cryptography.RandomNumberGenerator]::GetBytes(32))
   ```
   Or on Linux/macOS:
   ```bash
   export UVH_ADMIN_USER="traffic_admin"
   export UVH_ADMIN_PASSWORD="<strong-unique-password>"
   export UVH_SESSION_SECRET="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
   ```

### Environment Variables Reference

| Variable | Required | Default | Purpose |
|---|---:|---|---|
| `UVH_ADMIN_USER` | Yes | None (fail closed) | Administrator username |
| `UVH_ADMIN_PASSWORD` | Yes | None (fail closed) | Administrator password |
| `UVH_SESSION_SECRET` | Yes | None (fail closed) | Secret key for HMAC-SHA256 cookie signing |
| `HOST` | No | `127.0.0.1` (`server.py` default) | Bind address |
| `PORT` | No | `8000` | HTTP server port |
| `UVH_TRAFFIC_CADENCE` | No | `4` | Inference interval for traffic model |
| `UVH_APP_MODE` | No | `PROTOTYPE` | Reported application mode badge |
| `UVH_JPEG_QUALITY` | No | `75` | MJPEG compression quality (`30`–`95`) |
| `UVH_MAX_UPLOAD_MB` | No | `500` | Max custom video upload size (`POST /api/upload/{road_id}`) |
| `UVH_TRUST_PROXY` | No | `0` | Trust `X-Forwarded-For` for rate-limiter IP attribution |
| `UVH_ALLOWED_ORIGIN` | No | Empty | Explicit allowed origin (e.g., `https://traffic.example.local`) behind reverse proxy |
| `DATA_DIR` / `DB_PATH` | No | `data` / `data/analytics.db` | Analytics database path |

> [!CAUTION]
> `UVH_DISABLE_AUTH` is strictly ignored outside active `pytest` runs (`dashboard/auth.py` and `dashboard/server.py`) and explicitly rejected by `run_dashboard.ps1`. Never set it in production environments.

---

## 4. Local Windows Deployment

Start cleanly with preflight validation:
```powershell
.\run_dashboard.ps1
```
Optional custom port or Python executable:
```powershell
.\run_dashboard.ps1 -Port 8001 -PythonExe "C:\path\to\python.exe"
```
`run_dashboard.ps1` verifies Python, `pip check`, required module imports, `scripts/verify_assets.py`, writable `data/` & `uploads/custom/`, port availability, `UVH_DISABLE_AUTH` absence, credential configuration, and launches:
```powershell
python -m uvicorn dashboard.server:app --host 127.0.0.1 --port 8000 --workers 1
```

---

## 5. Docker Deployment

[Dockerfile](../Dockerfile) and [docker-compose.yml](../docker-compose.yml) build a non-root `python:3.11-slim` CPU image running a single Uvicorn worker (`--workers 1`):

1. Ensure `.env` (gitignored and dockerignored) or your shell defines `UVH_ADMIN_USER`, `UVH_ADMIN_PASSWORD`, and `UVH_SESSION_SECRET`.
2. Verify external `uploads/` and `weights/` are populated (`configs/`, `weights/`, and `uploads/` are mounted into `/app`).
3. Build and start:
   ```powershell
   docker compose up -d --build
   docker compose ps
   docker compose logs -f traffic-controller
   ```
4. Stop cleanly:
   ```powershell
   docker compose down
   ```
- `docker-compose.yml` maps port `"8000:8000"` (`http://localhost:8000`) to match the project deployment contract; on shared or untrusted networks, change `ports:` to `"127.0.0.1:8000:8000"` (or place the container behind a TLS reverse proxy and host firewall).
- `Dockerfile` executes `CMD ["python", "dashboard/server.py"]`, which runs `uvicorn.run(app, host=host, port=port, workers=1)` cleanly in single-worker mode.
- The container `HEALTHCHECK` calls `GET /api/state` (public read-only telemetry).
- SQLite analytics persist in the named Docker volume `uvh26_traffic_data`.

---

## 6. Process Model & Optional Secured LAN Exposure

- **Single-Worker Requirement:** UVH-26 stores active sessions (`SessionManager`), video decoders (`VideoPipeline`), `DecisionStore`, `SignalStateMachine`, and MJPEG frame caches in memory inside a single Python process. **Do not** launch multiple Uvicorn workers (`--workers > 1`), as authentication cookies and pipeline state are not shared across worker processes.
- **Secured LAN Exposure:** Default deployment binds `127.0.0.1`. If remote LAN operators must access the UI:
  1. Terminate **TLS/HTTPS** at a local reverse proxy (e.g., Nginx, Caddy, IIS/Traefik) forwarding `Host`, `X-Forwarded-Proto: https`, and `X-Forwarded-For` to `127.0.0.1:8000`.
  2. Set `UVH_TRUST_PROXY=1` and `UVH_ALLOWED_ORIGIN=https://<your-lan-hostname>` so `Secure` cookies, CSRF checks, and per-client login rate limiting operate accurately.
  3. Restrict host firewall rules so port `8000` is unreachable directly except via the TLS reverse proxy, and permit LAN access only from authorized operator subnets.

---

## 7. Shutdown, Logs & Backup Recovery

- **Shutdown:** Click **■ STOP ANALYSIS** in the dashboard (or press `Ctrl+C` / run `docker compose down`). Avoid forceful `kill` when unnecessary so `AnalyticsLogger` flushes queued SQLite rows cleanly.
- **Logs:** Uvicorn logs to stdout/stderr with timestamps (`YYYY-MM-DD HH:MM:SS [LEVEL] module: message`). Passwords, session tokens, and secrets are never logged. Wait for custom uploads in `uploads/custom/` and clean old custom videos periodically if disk space grows.
- **Backups:** Back up `.env` securely outside Git, keep verified external asset copies per [ASSET_MANIFEST.json](../ASSET_MANIFEST.json), and snapshot `data/analytics.db` (or the `uvh26_traffic_data` Docker volume) while the pipeline is stopped.
