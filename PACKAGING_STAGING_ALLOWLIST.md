# Packaging Staging Allowlist (Phase H)

**Target Branch:** `feature/uvh26-reproducible-packaging`

## 1. Application Source
- `schemas/__init__.py`, `schemas/contracts.py`
- `system_health/__init__.py`, `system_health/health_monitor.py`, `system_health/mode_manager.py`
- `decision/emergency_manager.py`, `decision/fairness_scheduler.py`, `decision/road_load.py`
- `analytics/db.py`, `analytics/logger.py`, `analytics/reports.py`
- `control/__init__.py`, `control/clock.py`, `control/main_loop.py`, `control/signal_state_machine.py`, `control/video_modes.py`
- `detection/base.py`, `detection/factory.py`
- `tracking/__init__.py`, `tracking/road_assignment.py`, `tracking/road_metrics.py`, `tracking/sort_tracker.py`
- `dashboard/server.py`, `dashboard/static/index.html`, `dashboard/static/script.js`, `dashboard/static/styles.css`

## 2. Configuration
- `configs/constants.py`, `configs/control.yaml`, `configs/health_thresholds.yaml`, `configs/models.yaml`, `configs/roads.yaml`, `configs/signal_timing.yaml`

## 3. Tests (All 43 Untracked `tests/test_*.py` Modules)
- All `tests/test_*.py` files (excluding `__pycache__/`).

## 4. Dependency & Ignore Files
- `.gitignore`, `.python-version`, `requirements.txt`, `requirements-lock.txt`, `pytest.ini`

## 5. Docker Files
- `Dockerfile`, `docker-compose.yml`, `.dockerignore`

## 6. Asset Documentation, Manifest & Verification Utility
- `ASSET_SETUP.md`, `ASSET_MANIFEST.json`, `scripts/verify_assets.py`

## 7. Packaging & Verification Documentation
- `PACKAGING_FILE_INVENTORY.md`, `PACKAGING_STAGING_ALLOWLIST.md`

## Deliberately Excluded
- All `uploads/*.mp4`, `weights/**/*.onnx`, `weights/**/*.pt`, `weights/**/*.pth`
- `docker-compose.override.yml`, `__pycache__/`, `*.pyc`, `*.db`, `*.log`, `phase*.txt`, `tmp_*.txt`, `temp_*.txt`, `scratch/` untracked outputs.
