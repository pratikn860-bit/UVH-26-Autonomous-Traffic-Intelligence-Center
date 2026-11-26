# UVH-26 Repository Packaging Report (Step 9)

**Original Release Commit:** `5f90edd` (`main`, annotated tag `v1.0-uvh26-prototype`, preserved unchanged)  
**Packaging Branch:** `feature/uvh26-reproducible-packaging`  
**Source & Asset Packaging Commits:** `d6ff3f7` + `f8b189e` (verified in fresh clone)  
**Overall Reproducibility Classification:** **`SOURCE_PACKAGING_COMPLETE`**  

> [!IMPORTANT]
> **Source Completeness vs. External Assets:** The repository is now 100% source-complete (all application modules, configs, 369-test suite, dependencies, and portable Docker definitions are tracked). Large video streams (`uploads/*.mp4`) and model weights (`weights/**/*.onnx`, `weights/emergency/best.pt`) remain external assets provisioned via [ASSET_SETUP.md](file:///d:/uhv%20model/ASSET_SETUP.md) and verified by [scripts/verify_assets.py](file:///d:/uhv%20model/scripts/verify_assets.py). A clone without external assets cannot run live video inference.

---

## 1. Files Packaged (`88` in `d6ff3f7` + `2` updated in `f8b189e`)

- **Application Source (`25` files):** `schemas/` (`__init__.py`, `contracts.py`), `system_health/` (`__init__.py`, `health_monitor.py`, `mode_manager.py`), `decision/` (`emergency_manager.py`, `fairness_scheduler.py`, `road_load.py`), `analytics/` (`db.py`, `logger.py`, `reports.py`), `control/` (`__init__.py`, `clock.py`, `main_loop.py`, `signal_state_machine.py`, `video_modes.py`), `detection/` (`base.py`, `factory.py`), `tracking/` (`__init__.py`, `road_assignment.py`, `road_metrics.py`, `sort_tracker.py`), `dashboard/` (`server.py`, `static/index.html`, `static/script.js`, `static/styles.css`).
- **Configuration (`6` files):** `configs/constants.py`, `configs/control.yaml`, `configs/health_thresholds.yaml`, `configs/models.yaml`, `configs/roads.yaml`, `configs/signal_timing.yaml`.
- **Test Modules (`43` added, `47` total):** All remaining `tests/test_*.py` modules completing the `369`-test suite.
- **Dependencies & Test Config (`5` files):** `requirements.txt`, `requirements-lock.txt`, `.python-version` (`3.14.3`), `pytest.ini`, `.gitignore`.
- **Docker Definitions (`3` files):** `Dockerfile`, `docker-compose.yml`, `.dockerignore` (validated via `docker compose config -q`, exit `0`; Docker daemon itself was not running so live container runtime is `NOT_VERIFIED`).
- **Asset & Packaging Docs (`6` files):** `ASSET_MANIFEST.json`, `ASSET_SETUP.md`, `scripts/verify_assets.py`, `PACKAGING_FILE_INVENTORY.md`, `PACKAGING_STAGING_ALLOWLIST.md`.

---

## 2. Exclusions & Deleted Tracked Weight Treatment

- **`.gitignore` Exclusions:** `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.venv/`, `.env`, `docker-compose.override.yml`, `*.db`, `*.log`, `runtime_logs*.txt`, `docker_logs*.txt`, `phase*.txt`, `tmp_*.txt`, `temp_*.txt`, `_bench_*/`, `/uploads/*.mp4`, `/uploads/custom/`, `/weights/**/*.onnx`, `/weights/**/*.pt`, `/weights/**/*.pth`.
- **Deliberately Excluded:** `uploads/`, `weights/`, `docker-compose.override.yml`, untracked `scratch/` diagnostic scripts/images, runtime logs, SQLite DBs.
- **Deleted Tracked Weights:** `weights/RT-DETRv2-S/UVH-26-MV-RT-DETRv2-S.pth` and `weights/RT-DETRv2-X/UVH-26-MV-RT-DETRv2-X.pth` remain untouched (`D` in local working tree) as unused by the ONNX pipeline.

---

## 3. External Asset Manifest & SHA-256 Verification

All `7` required external assets (`uploads/road1.mp4`–`road4.mp4`, `weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.onnx`, `weights/emergency/best.onnx`, `weights/emergency/best.pt`) are documented in [ASSET_MANIFEST.json](file:///d:/uhv%20model/ASSET_MANIFEST.json) and verified `[OK]` by `python scripts/verify_assets.py` (exit `0`).

---

## 4. Fresh-Clone Verification Results (`f8b189e`)

Executed in an isolated temporary clone outside `D:\uhv model` (see [FRESH_CLONE_VERIFICATION_RESULTS.json](file:///d:/uhv%20model/FRESH_CLONE_VERIFICATION_RESULTS.json)):

1. **Clean `.venv` Install:** `pip install -r requirements-lock.txt` on Python `3.14.3` exited `0` (`143.09s`).
2. **Asset Verification:** `python scripts/verify_assets.py` exited `0` (`7/7` assets matched SHA-256).
3. **Import Verification:** All `10/10` critical modules (`control.video_pipeline`, `control.main_loop`, `control.signal_state_machine`, `control.decision_store`, `detection.dual`, `detection.factory`, `tracking.emergency_tracker`, `tracking.sort_tracker`, `dashboard.api`, `dashboard.server`) imported cleanly.
4. **Full Pytest Suite:** `369 collected, 369 passed, 0 failed, 0 skipped` (`44.07s`, exit `0`).
5. **Application Startup:** `start_system(mode="PRODUCTION")` + `uvicorn` on an isolated ephemeral port returned `HTTP 200` on `/api/state` with all 9 state keys (`decision`, `degraded_reasons`, `emergencies`, `emergency_history`, `roads`, `signal`, `system_mode`, `telemetry`, `timestamp`).
6. **Git Cleanliness:** `git status --short` in the fresh clone after tests and startup was completely clean (`""`).

---

## 5. Remaining Limitations

1. External video and model assets must be provisioned separately before running live inference or the full 369-test suite.
2. Live Docker container execution (`docker compose up`) was not verified because the Docker Desktop daemon is not running (`docker compose config -q` syntax check passed).
3. Prototype scope limitations from Step 8 remain unchanged (prerecorded MP4 streams only, `best.onnx` Road 1 full-frame false positives, not certified for physical traffic signal control).
