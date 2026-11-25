# UVH-26 — STEP 5 CHANGED FILES INVENTORY

**Branch:** `feature/step5-emergency-latency-optimization`  
**Base Commit:** `4a22412775adb6f97f22735647afee976b4638a0`

## Modified Files

| File | Summary of Changes |
|---|---|
| [`configs/video_pipeline.yaml`](file:///d:/uhv%20model/configs/video_pipeline.yaml) | Added Step 5 configuration parameters (`emergency_candidate_burst_enabled`, `emergency_surveillance_cadence: 1`, `traffic_counting_cadence: 2`, `hard_starvation_ceiling_sec: 1.20`, `ordinary_starvation_threshold_sec: 0.80`, `candidate_burst_max_turns: 3`, `normal_max_consecutive_turns: 2`). |
| [`detection/dual.py`](file:///d:/uhv%20model/detection/dual.py) | Added `VALID_EMERGENCY_CATEGORY_IDS = (100, 101, 102)` and `is_valid_emergency_candidate(det)`. Added `skip_traffic: bool = False` to `detect()`, `_detect_direct_ort()`, and `_detect_fallback()` while preserving `_shared_preprocess()`. |
| [`backend-api/process_worker.py`](file:///d:/uhv%20model/backend-api/process_worker.py) | Added `skip_traffic: bool = False` forwarding in `ProcessWorker.detect()` with cached `inspect.signature` backward compatibility for mock detectors. |
| [`tracking/emergency_tracker.py`](file:///d:/uhv%20model/tracking/emergency_tracker.py) | Added `threading.RLock()` thread safety to `EmergencyTracker`, `has_unconfirmed_tracks()`, `get_max_unconfirmed_confidence()`, and `reset_unconfirmed()` (purges only `_UNCONFIRMED` tracks on loop boundaries while preserving confirmed tracks). |
| [`control/video_pipeline.py`](file:///d:/uhv%20model/control/video_pipeline.py) | Added `UVH26_EMERGENCY_CANDIDATE_BURST` feature flag (`is_emergency_candidate_burst_enabled()`), `is_valid_emergency_candidate_detection()`, `self._candidate_lock`, `playback_epochs`, `_on_video_loop()`, `_is_signal_preemption_dependent()`, asymmetric cadence (`cadence=2` for traffic, `skip_traffic=True` on bursts), 4-tier `_select_next_road()` (`1.20s / 0.80s / burst<=3 / normal<=2`), burst release on confirmation, duplicate event publication guard, and TTL preemption dependency protection. |

## Added Files

| File | Purpose |
|---|---|
| [`tests/test_step5_emergency_architecture.py`](file:///d:/uhv%20model/tests/test_step5_emergency_architecture.py) | Dedicated 31-test verification suite covering Gates 1–8. |
| [`scratch/verify_step5_live.py`](file:///d:/uhv%20model/scratch/verify_step5_live.py) | Live 4-road verification probe script (non-production scratch). |
| `audit/emergency_optimization/STEP5_*` | Step 5 implementation report, changed files inventory, and JSON result artifacts. |

## Untouched / Protected Components

- Production server / container on port 8000 (not stopped or modified).
- Model weights (`weights/`), confidence threshold (`0.60`), three-hit confirmation (`confirm_hits=3`, `window_size=5`), and signal timings (`yellow_sec=3.0`, `all_red_sec=2.0`, `emergency_max_sec=30.0`).
- All 294 existing baseline tests (preserved unmodified).
