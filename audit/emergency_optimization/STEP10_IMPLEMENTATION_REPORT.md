# Step 10B Implementation Report — Full-Frame Emergency Bounding-Box Guard (`0.99`)

**Branch:** `feature/step10-complete-working-project` (base `9633bff`)  
**Production File Modified:** [`detection/dual.py`](../../detection/dual.py)  
**Test File Updated:** [`tests/test_step10_fullframe_guard.py`](../../tests/test_step10_fullframe_guard.py)  

---

## 1. Engineering Change Summary

Step 10 initially set `MAX_EMERGENCY_BOX_AREA_RATIO = 0.85` in [`detection/dual.py`](../../detection/dual.py), which eliminated Road 1 full-frame `cat=102` false positives but also rejected `34` qualifying (`>= 0.60`, `36` total `>= 0.15`) close-up Road 4 ambulance frames reaching `area_ratio = 0.8529..0.9823` in the vertical `480x864` stream.

Step 10B recalibrates `MAX_EMERGENCY_BOX_AREA_RATIO` from **`0.85` to `0.99`** based on the empirical separation gap between genuine close-up Road 4 ambulance detections (`max area_ratio = 0.9823`) and Road 1 full-frame `cat=102` false detections (`min >= 0.60 area_ratio = 0.9957`, range `0.9957..0.9972`, separation margin `0.0134`).

`is_valid_emergency_geometry(det, orig_w, orig_h)` executes strictly **after** native coordinate mapping/clamping and **before** candidate-hint activation (`_road_high_freq_until`) or downstream Emergency-V1 output:
- Rejects non-finite (`NaN`/`inf`) coordinates, invalid dimensions, zero/negative area, and oversized boxes (`clamped_area / (orig_w * orig_h) > 0.99`).
- Applies uniformly to all canonical emergency classes (`100`, `101`, `102`).
- Leaves the normal Traffic YOLOv11-S inference path untouched.

---

## 2. Gate A — Full Real-Video ONNX Validation (`0.99`)

### 2.1 Road 1 (`uploads/road1.mp4`, `383` frames, `640x360` @ `25 FPS`)
Source evidence: [STEP10_ROAD1_FALSE_POSITIVE_RESULTS.json](STEP10_ROAD1_FALSE_POSITIVE_RESULTS.json)

| Metric | Result |
|---|---|
| Total source frames scanned | `383` |
| Total raw ONNX Emergency-V1 detections (`>= 0.15`) | `405` (across `316` unique frames) |
| Raw detections `>= 0.60` | `23` (`area_ratio = 0.9957..0.9972`) |
| Geometrically accepted detections (`<= 0.99`) | `125` (all `< 0.60`) |
| Geometrically rejected detections (`> 0.99`) | `280` (includes all `23` `>= 0.60` + `257` `< 0.60`) |
| Unique frames with accepted qualifying (`>= 0.60`) | **`0`** |
| Confirmed emergency events (`3-of-5`) | **`0`** |
| Preemption requests / `YELLOW` / `GREEN` grants | **`0` / `0` / `0`** |
| Status | **`PASS`** |

### 2.2 Road 4 (`uploads/road4.mp4`, `606` frames, `480x864` @ `60 FPS`)
Source evidence: [STEP10_ROAD4_DETECTION_RESULTS.json](STEP10_ROAD4_DETECTION_RESULTS.json)

| Metric | Result |
|---|---|
| Total source frames scanned | `606` |
| Total raw ONNX Emergency-V1 detections (`>= 0.15`) | `187` (across `146` unique frames) |
| Raw detections `>= 0.60` | `71` |
| Geometrically accepted detections (`<= 0.99`) | `187` (`100%`) |
| Geometrically rejected detections (`> 0.99`) | **`0`** |
| Unique frames with accepted qualifying (`>= 0.60`) | **`71`** (`70` `cat=100`, `1` `cat=101`) |
| Confirmed emergency events (`3-of-5`) | `3` (frames `450`, `487`, `507`) |
| Visibility interval (`>= 0.60`) | Frames `441..579` (`7.35s..9.65s`) |
| Visual ground-truth audit (frames `441`, `479`, `511`, `579`) | **`TRUE_POSITIVE`** (Misericordia di Firenze ambulance) |
| Status | **`PASS`** |

---

## 3. Unit & Integration Guard Tests (`tests/test_step10_fullframe_guard.py`)

`python -m pytest tests/test_step10_fullframe_guard.py -v` -> **`8 passed, 0 failed in 3.03s`**:
- All 12 geometry boundary assertions verified (`99.5%` REJECT, `99.1%` REJECT, `99.0%` exact ACCEPT, `98.9%` ACCEPT, `98.23%` ACCEPT, `25.0%` ACCEPT, out-of-frame clamped `<= 0.99` ACCEPT / `> 0.99` REJECT, zero/negative/`NaN`/`inf`/invalid frame dims REJECT).
- Canonical classes `100`, `101`, `102` all guarded; Traffic YOLO untouched.
- Full-frame rejection verified prior to `_road_high_freq_until` candidate activation and `EmergencyTracker` / `DecisionStore` / `SignalStateMachine` publication.
