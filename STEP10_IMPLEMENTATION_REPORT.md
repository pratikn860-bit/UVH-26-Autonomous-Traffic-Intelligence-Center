# STEP 10 IMPLEMENTATION REPORT

**Branch:** `feature/step10-complete-working-project` (branched from `main` @ `9633bff`)  
**Date:** 2026-11-26  

---

## 1. Implementation Summary

Added the geometric bounding-box sanity guard to [detection/dual.py](file:///detection/dual.py) on the Emergency-V1 path only (leaving Traffic YOLOv11-S untouched and preserving all locked confidence, tracker, scheduler, and FSM constants):

- Constant: `MAX_EMERGENCY_BOX_AREA_RATIO = 0.85` (inclusive: `ratio <= 0.85` accepted, `ratio > 0.85` rejected).
- Helper: `is_valid_emergency_geometry(det, orig_w, orig_h)` validates positive finite native frame dimensions, finite numeric coordinates (`not NaN`/`inf`/`bool`), positive raw width/height, clamps `[x1, y1, x2, y2]` to `[0, orig_w] x [0, orig_h]`, rejects zero/negative clamped area, and enforces `((cx2 - cx1) * (cy2 - cy1)) / (orig_w * orig_h) <= 0.85`.
- Integration points: Executed in both `_detect_direct_ort()` and `_detect_fallback()` after mapping to `(orig_w, orig_h)` and clamping, **before** `is_valid_emergency_candidate()`, `_road_high_freq_until` updates, or `emergency_dets` output emission.

## 2. Part C Boundary & Candidate-Scheduling Regression Tests

Created [tests/test_step10_fullframe_guard.py](file:///tests/test_step10_fullframe_guard.py) (`8` tests, all passing):
- All 12 geometry cases (`99.5%`, `90%`, `85.1%` rejected; exact `85%`, `84.9%`, `25%` accepted; partially out-of-frame clamped before evaluation; zero/negative area, `NaN`, `inf`, invalid `orig_w`/`orig_h` safely rejected).
- Canonical classes `100`, `101`, `102` guarded uniformly; Traffic YOLO `>85%` boxes untouched.
- Candidate-scheduling independence: valid `0.25` box activates `_road_high_freq_until` and ages `EmergencyTracker` without counting as a qualifying hit; `99.5%` `0.73` box is rejected before `_road_high_freq_until`, `DecisionStore`, or `SignalStateMachine`.

## 3. Part D Full Road 1 & Road 4 ONNX Scan Findings

- **Road 1 (`383` frames):** `375` oversized `>=0.15` (`23` `>=0.60`, `area_ratio = 0.9957..0.9972`) rejected, `0` false confirmations, `0` publications, `0` preemption requests, `0` `YELLOW` initiations, `0` `GREEN` grants (`PASS`).
- **Road 4 (`606` frames):** `37` qualifying (`>=0.60`) detections accepted (`frames 441..469`, `485..497`, `525..529`, `579`), **`34` qualifying (`36` total) close-up detections in `frames 470..524` (`area_ratio = 0.8529..0.9823`) rejected by `0.85`**, fragmenting the track (`PARTIAL` — threshold too tight for close-up portrait ambulance).
