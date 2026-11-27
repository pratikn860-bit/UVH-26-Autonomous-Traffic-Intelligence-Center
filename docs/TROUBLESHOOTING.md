# UVH-26 Troubleshooting Guide

Common configuration, startup, authentication, video streaming, and deployment issues and their verified resolutions.

---

## 1. Missing or Rejected Authentication Environment Variables
- **Symptom:** `run_dashboard.ps1` exits with `Missing required authentication environment variable(s)` or rejects placeholder values (`change_me`), or `POST /api/auth/login` returns HTTP `503`.
- **Cause:** `UVH_ADMIN_USER`, `UVH_ADMIN_PASSWORD`, or `UVH_SESSION_SECRET` is unset, whitespace-only, uses `.env.example` placeholder strings, or `UVH_SESSION_SECRET` is shorter than 16 characters.
- **Resolution:** Export strong values in the active PowerShell session (or `.env` for Docker Compose):
  ```powershell
  $env:UVH_ADMIN_USER = "traffic_admin"
  $env:UVH_ADMIN_PASSWORD = "<strong-password>"
  $env:UVH_SESSION_SECRET = [Convert]::ToBase64String([System.Security.Cryptography.RandomNumberGenerator]::GetBytes(32))
  ```

## 2. `UVH_DISABLE_AUTH` Rejection Error
- **Symptom:** `run_dashboard.ps1` exits with `ERROR: UVH_DISABLE_AUTH is strictly forbidden outside automated pytest runs`, or protected APIs still return `401` even when `UVH_DISABLE_AUTH=1` is set.
- **Cause:** Security hardening restricts `UVH_DISABLE_AUTH` strictly to active `pytest` execution (`dashboard/auth.py` and `dashboard/server.py`), and `run_dashboard.ps1` forbids it in production launches.
- **Resolution:** Remove the variable (`Remove-Item Env:UVH_DISABLE_AUTH`) and log in with valid Administrator credentials.

## 3. Invalid Login or HTTP `429 Too Many Requests`
- **Symptom:** Login returns `401 Invalid administrator credentials.` or `429 Too many failed login attempts. Try again shortly.`
- **Cause:** Mismatched `UVH_ADMIN_USER`/`UVH_ADMIN_PASSWORD`, or `10` failed attempts from the same IP within `60` seconds.
- **Resolution:** Wait for the `Retry-After` cooldown window (up to 60 seconds) and enter the exact credentials configured in the server environment.

## 4. Cross-Origin `403 Cross-origin request rejected.` Behind a Proxy
- **Symptom:** `POST /api/auth/login`, `/api/start`, `/api/stop`, or `/api/upload/*` returns `403` when accessed through a custom hostname or reverse proxy.
- **Cause:** CSRF middleware verifies that `Origin` / `Referer` host matches `Host` / `X-Forwarded-Host` or `UVH_ALLOWED_ORIGIN`.
- **Resolution:** Configure your reverse proxy to forward accurate `Host` / `X-Forwarded-Host` headers or set `UVH_ALLOWED_ORIGIN=https://<your-hostname>`.

## 5. Missing Python Dependencies (`python-multipart`, `onnxruntime`, `cv2`)
- **Symptom:** Startup fails with `RuntimeError: Form data requires "python-multipart"` or `pip check` fails in `run_dashboard.ps1`.
- **Cause:** Incomplete environment setup or stale global Python interpreter instead of project venv.
- **Resolution:**
  ```powershell
  & "$env:LOCALAPPDATA\UVH26\venv314\Scripts\python.exe" -m pip install -r requirements-lock.txt
  ```
  Always pass `-PythonExe <path-to-venv-python>` if your virtual environment is in a non-default location.

## 6. External Model or Video Asset Errors
- **Symptom:** `run_dashboard.ps1` or `POST /api/start` fails reporting missing `uploads/road*.mp4` or `weights/.../best.onnx` / `UVH-26-MV-YOLOv11-S.onnx`, or `test_emergency_detector_startup` fails on missing `best.pt`.
- **Cause:** Git excludes large media/model binaries (`.gitignore`).
- **Resolution:** Restore the 7 asset files per [ASSET_SETUP.md](../ASSET_SETUP.md) and confirm `[OK]` on all 7 items with:
  ```powershell
  python scripts/verify_assets.py
  ```

## 7. Custom Video Upload Rejected (`400` or `413`)
- **Symptom:** Uploading a file fails with HTTP `400` (`Unsupported video format`, `Corrupt video`) or HTTP `413` (`exceeds maximum allowed size`).
- **Resolution:** Ensure the file is a readable `.mp4`, `.avi`, `.mov`, or `.mkv` video stream with valid frame count/FPS/resolution and size `<= UVH_MAX_UPLOAD_MB` (default `500` MB).

## 8. Camera Streams Stuck on `IDLE` or Slow `START`/`STOP` Response
- **Symptom:** Camera tiles stay idle or `START ANALYSIS`/`STOP ANALYSIS` stalls in the browser.
- **Cause:** Either `START ANALYSIS` has not been clicked (`dashboard/server.py` starts idle by design), OR stale tabs hold open HTTP/1.1 sockets. Browsers allow only 6 HTTP/1.1 connections per `host:port` (`4` MJPEG streams + `1` SSE = `5`).
- **Resolution:** Close duplicate browser tabs pointing to the same `host:port`, refresh the page, log in cleanly, and click **▶ START ANALYSIS**. Ensure you are not forcing `--workers > 1`.

## 9. SSE Showing `DISCONNECTED`
- **Symptom:** Top metrics stop refreshing and telemetry `CONNECTION` turns `DISCONNECTED`.
- **Cause:** Server stopped, session expired (`28,800s`), or session was revoked by logout on another tab.
- **Resolution:** Check server logs; if session expired, the UI automatically prompts for login again. Re-authenticate via **Admin Login**.

## 10. Port `8000` Already in Use
- **Symptom:** `run_dashboard.ps1` exits with `Port 8000 on 127.0.0.1 is already in use.`
- **Cause:** Another server or Docker container (`uvh26_traffic_core`) is already bound to port `8000`.
- **Resolution:** Launch on another port (`.\run_dashboard.ps1 -Port 8001` or `--port 8001`) or stop the conflicting service.

## 11. CPU Saturation / Low AI Inference FPS / Insufficient RAM
- **Symptom:** Low `AI INFERENCE` FPS (`< 1.0 FPS`), `DEGRADED` status, or memory pressure during 4-road runs.
- **Cause:** Host has fewer than 4 cores or heavy concurrent CPU workloads while decoding Road 2 4K (`3840×2160 @ 50 FPS`) + dual ONNX models.
- **Resolution:** Close unnecessary background applications, verify `UVH_TRAFFIC_CADENCE=4`, and ensure OpenCV/Torch thread caps (`detection/dual.py`) are active cleanly in a dedicated 4+ core / 4+ GB RAM environment.

## 12. Docker Build or Startup Failures
- **Symptom:** `docker compose up` exits reporting missing `UVH_ADMIN_USER`/`UVH_ADMIN_PASSWORD`/`UVH_SESSION_SECRET`, daemon unavailable, or container unhealthy.
- **Resolution:** Start Docker Desktop / Docker Engine, define all 3 auth variables in `.env` or your shell, confirm `uploads/` and `weights/` exist on host for volume mounts, and run `docker compose up -d --build`.

## 13. Windows Path & PowerShell Execution Policy Issues
- **Symptom:** PowerShell blocks `run_dashboard.ps1` (`running scripts is disabled on this system`) or fails on workspace paths containing spaces (`D:\uhv model`).
- **Resolution:** Quote paths containing spaces (`Set-Location "D:\uhv model"`) and run with:
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\run_dashboard.ps1
  ```
