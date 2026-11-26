# Step 10B & 10C Implementation Report — `0.99` Full-Frame Guard & Emergency Preemption Latch

**Branch:** `feature/step10-complete-working-project`  
**Production Files Modified:** [`detection/dual.py`](../../detection/dual.py), [`control/signal_state_machine.py`](../../control/signal_state_machine.py)  
**Test Suites:** [`tests/test_step10_fullframe_guard.py`](../../tests/test_step10_fullframe_guard.py) (`8 passed`), [`tests/test_step10c_yellow_preemption_latch.py`](../../tests/test_step10c_yellow_preemption_latch.py) (`14 passed`)  

---

## 1. Step 10B — Full-Frame Emergency Bounding-Box Guard (`0.99`)

In [`detection/dual.py`](../../detection/dual.py), `MAX_EMERGENCY_BOX_AREA_RATIO = 0.99` (`is_valid_emergency_geometry`) executes strictly after native coordinate mapping/clamping and before candidate-hint activation (`_road_high_freq_until`) or downstream Emergency-V1 output:
- Rejects non-finite (`NaN`/`inf`), invalid frame dims, zero/negative area, and oversized boxes (`area_ratio > 0.99`).
- **Road 1 (`uploads/road1.mp4`, `383` frames):** Rejects `280` oversized boxes (`all 23 >= 0.60`), yielding **`0` accepted qualifying frames, `0` confirmations, `0` preemptions, `0` `YELLOW`s** ([STEP10_ROAD1_FALSE_POSITIVE_RESULTS.json](STEP10_ROAD1_FALSE_POSITIVE_RESULTS.json)).
- **Road 4 (`uploads/road4.mp4`, `606` frames):** Accepts **`71/71` qualifying detections (`0` rejected)** across frames `441..579` (`max area_ratio = 0.9823`), `3` confirmed tracks (`450`, `487`, `507`), visually verified `TRUE_POSITIVE` ([STEP10_ROAD4_DETECTION_RESULTS.json](STEP10_ROAD4_DETECTION_RESULTS.json)).

---

## 2. Step 10C — Emergency Preemption Latch (`control/signal_state_machine.py`)

In [`control/signal_state_machine.py`](../../control/signal_state_machine.py), `SignalStateMachine` now maintains an explicit `_emergency_preemption_latched` flag (exposed via the read-only `emergency_preemption_latched` property):
1. **Latch Acquisition:** Set to `True` when an `EMERGENCY_PREEMPTION` request initiates `GREEN -> YELLOW` (in `_enter(YELLOW)`) or upgrades/retargets an active `YELLOW` transition.
2. **Protection Across `YELLOW -> ALL_RED_CLEARANCE -> Emergency GREEN`:**
   - While `_emergency_preemption_latched` is `True` in `YELLOW`, any non-`EMERGENCY_PREEMPTION` request (`NORMAL_PRIORITY`, stale fallback) is **rejected (`return False`)** without modifying `_next_road` or restarting `YELLOW`.
   - Duplicate `EMERGENCY_PREEMPTION` requests for the already latched `_next_road` are **idempotent (`return True`)** and preserve `_phase_start_time`.
   - Competing `EMERGENCY_PREEMPTION` requests for another road retarget `_next_road` in-place while preserving `_phase_start_time` and `_emergency_preemption_latched = True`.
   - `ALL_RED_CLEARANCE` continues rejecting all transition requests for `>= 2.0s`.
3. **Latch Release & Phase Attribution:** When `ALL_RED_CLEARANCE` completes into `GREEN`, `_current_phase_is_emergency` is set from `_emergency_preemption_latched or _emergency_preemption`, and `_emergency_preemption_latched` is cleared (`False`) only after entering `GREEN` (or on explicit `FLASHING_RED_FAILSAFE` abort).

---

## 3. Deterministic Regression Verification

- `tests/test_step10c_yellow_preemption_latch.py` (`14` cases) + `tests/test_step10_fullframe_guard.py` (`8` cases): **`22 passed in 3.09s`**.
- Step 6A/6B hardening suites: **`44 passed in 10.85s`**.
- Full suite (`python -m pytest tests -q`): **`391 passed, 0 failed, 0 skipped in 27.85s`**.
