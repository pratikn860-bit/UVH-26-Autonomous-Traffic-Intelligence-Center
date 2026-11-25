# UVH-26 Packaging File Inventory

**Branch:** `feature/uvh26-reproducible-packaging`  
**Base Commit:** `5f90edd` (`main`, tag `v1.0-uvh26-prototype`)  
**Initial Repo State:** `75` tracked files, `2` locally deleted `.pth` weights (`weights/RT-DETRv2-S/UVH-26-MV-RT-DETRv2-S.pth`, `weights/RT-DETRv2-X/UVH-26-MV-RT-DETRv2-X.pth`), `685` untracked files.

---

## 1. Tracked Core Files Already Committed (Preserved Unchanged)
- `control/decision_store.py`, `control/video_pipeline.py`
- `detection/dual.py`
- `tracking/emergency_tracker.py`
- `dashboard/api.py`
- `backend-api/process_worker.py`
- `configs/video_pipeline.yaml`
- `tests/test_step5_emergency_architecture.py`, `tests/test_step6a_verification_hardening.py`, `tests/test_step6b_integration_hardening.py`, `tests/test_step6b_hardening_A_B.py`
- `STEP6B_INTEGRATION_REPORT.md`, `STEP7_FINAL_BENCHMARK_REPORT.md`, `STEP7A_BENCHMARK_CLOSURE_AUDIT.md`, `STEP7A_TERMINOLOGY_CORRECTION.md`, `STEP8_FINAL_RELEASE_VERIFICATION_REPORT.md`, `STEP8_KNOWN_LIMITATIONS.md`, and `audit/emergency_optimization/STEP5..STEP8` artifacts.

## 2. Untracked Application Source & Runtime Configs (TO BE COMMITTED)
- `schemas/__init__.py`, `schemas/contracts.py`
- `system_health/__init__.py`, `system_health/health_monitor.py`, `system_health/mode_manager.py`
- `decision/emergency_manager.py`, `decision/fairness_scheduler.py`, `decision/road_load.py`
- `analytics/db.py`, `analytics/logger.py`, `analytics/reports.py`
- `control/__init__.py`, `control/clock.py`, `control/main_loop.py`, `control/signal_state_machine.py`, `control/video_modes.py`
- `detection/base.py`, `detection/factory.py`
- `tracking/__init__.py`, `tracking/road_assignment.py`, `tracking/road_metrics.py`, `tracking/sort_tracker.py`
- `dashboard/server.py`, `dashboard/static/index.html`, `dashboard/static/script.js`, `dashboard/static/styles.css`
- `configs/constants.py`, `configs/control.yaml`, `configs/health_thresholds.yaml`, `configs/models.yaml`, `configs/roads.yaml`, `configs/signal_timing.yaml`

## 3. Untracked Test Suite (TO BE COMMITTED — 43 test modules, completing the 369-test suite)
All 43 untracked `tests/test_*.py` modules (plus the 4 already-tracked test modules = 47 test modules, `369` collected tests). `__pycache__/` excluded.

## 4. Dependencies, Test Config & Portable Docker Definitions (TO BE COMMITTED)
- `requirements.txt`, `requirements-lock.txt`, `.python-version`, `pytest.ini`
- `Dockerfile`, `docker-compose.yml`, `.dockerignore` (`docker-compose.override.yml` excluded as local-only)

## 5. External Assets (EXCLUDED FROM GIT — Documented in `ASSET_MANIFEST.json` & `ASSET_SETUP.md`)
- `uploads/road1.mp4`, `uploads/road2.mp4`, `uploads/road3.mp4`, `uploads/road4.mp4`
- `weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.onnx`
- `weights/emergency/best.onnx`
- Optional/legacy: `weights/emergency/best.pt`, `uploads/custom/`, `uploads/synthetic*.mp4`

## 6. Local-Only / Generated Files (EXCLUDED)
- `__pycache__/`, `*.pyc`, `.pytest_cache/`, `*.db`, `*.log`, `runtime_logs*.txt`, `docker_logs*.txt`, `phase*.txt`, `tmp_*.txt`, `temp_*.txt`, `scratch/` (untracked scratch scripts/images), `docker-compose.override.yml`, `.venv/`.
- Locally deleted `.pth` weights: left untouched (`D` state preserved).
