# STEP 7A — BENCHMARK EVIDENCE CLOSURE AUDIT

**Audit Branch:** `feature/step7a-closure-audit`  
**Base Commit (Step 7):** `10510a5` (`perf(UVH-26): Step 7 final 10-run comparative 4-road benchmark & sign-off`)  
**Preserved History:** `4a22412 → 79229f4 → 4cca8ab → d102dd9 → 6e63d08 → 10510a5`  
**Audit Date:** 2026-11-25  

---

## 1. Git Baseline & Audit Scope

- **Base branch / commit:** `feature/step7-benchmark` @ `10510a5`
- **Audit branch:** `feature/step7a-closure-audit`
- **Scope:** Resolve the three open findings from the Step 7 benchmark without altering thresholds, timings, model weights, video assets, or original Step 7 data:
  1. Unexpected Road 1 `APPROACHING` confirmations (`1` in `control_off`, `2` in `optimized_on`).
  2. Missing Road 4 `YELLOW` transitions (`T5_YELLOW_ns = null`) in `optimized_on_01` and `optimized_on_02` (and `control_off_05`).
  3. Identical aggregate statistics for `T0A` (`>= 0.15`) and `T1` (`>= 0.60`) across all 20 trials.

---

## 2. Part A — Road 1 Event-by-Event Ground-Truth Findings & Classifications

A full **383-frame scan** of [uploads/road1.mp4](file:///d:/uhv%20model/uploads/road1.mp4) (`640x360`, `25.0 FPS`, `15.32s`) using `DualInferenceDetector` (`best.onnx`, `max_dim=416`) plus visual inspection of extracted frames ([road1_frame141.jpg](file:///d:/uhv%20model/scratch/road1_frame141.jpg) and [road1_frame213.jpg](file:///d:/uhv%20model/scratch/road1_frame213.jpg)) confirmed:
- **Zero emergency vehicles** (no Ambulance `100`, Fire Engine `101`, or Police Vehicle `102`) exist in `uploads/road1.mp4` — only commuter cars, a white camper/van, and two city buses.
- `best.onnx` emits **23 frames** of `category_id=102` (Police Vehicle) with a **full-frame bounding box** (`[1.5, 0.0, 638.0, 360.0]`, covering `~99.5%` of the `640x360` image) across three clusters:
  - Frames `138–150` (`5.52s–6.00s`, `12` frames, `0.603–0.730`)
  - Frames `205–218` (`8.20s–8.72s`, `7` frames, `0.603–0.634`)
  - Frames `298–307` (`11.92s–12.28s`, `4` frames, `0.601–0.615`)
- **Roads 2 & 3:** `road2.mp4` had `2` raw hits at frames `1785`/`1800` (`cat=101`) and `0` confirmed events across all 20 trials; `road3.mp4` had `0` raw hits and `0` confirmed events.

| Trial ID | Config | Road | Raw Detections | Confirmed (`APPROACHING`) | Published | False Preemptions (R1–3) | Classification |
|---|---|---:|---:|---:|---:|---:|---|
| `control_off_05` | `control_off` | 1 | 9 (trial total) | 1 | 0 | 0 | **`FALSE_POSITIVE`** |
| `optimized_on_01` | `optimized_on` | 1 | 11 (trial total) | 1 | 1 | 0 | **`FALSE_POSITIVE`** |
| `optimized_on_02` | `optimized_on` | 1 | 12 (trial total) | 1 | 1 | 0 | **`FALSE_POSITIVE`** |

*Root Cause:* Model-level false positive (`best.onnx` full-frame `cat=102` hallucination on normal highway traffic in `road1.mp4`); `EmergencyTracker` behaved per `3-of-5 >= 0.60` spec.

---

## Clarification: False Confirmations vs. False Signal Preemptions

To avoid ambiguity in the phrase *"zero false preemptions"*, this audit distinguishes five exact stages:

1. **`False emergency confirmation`:** A non-emergency vehicle is confirmed as an emergency (`APPROACHING`).
2. **`False preemption request`:** A false confirmation triggers an emergency preemption request to the signal controller.
3. **`False YELLOW initiation`:** A false preemption request initiates `YELLOW` clearance.
4. **`False emergency GREEN grant`:** `GREEN` is actually granted to an incorrectly identified emergency road.
5. **`Conflicting GREEN phases`:** Two incompatible roads receive `GREEN` simultaneously.

Audited counts across the 20 Step 7 trials:
- **`control_off_05`:** `1` false emergency confirmation (`published_count = 0`), **`0` false preemption requests**, **`0` false `YELLOW` initiations**, **`0` false emergency `GREEN` grants**, **`0` conflicting `GREEN` phases**.
- **`optimized_on_01` & `optimized_on_02`:** `1` false emergency confirmation each, **`1` false preemption request** each, and **`1` false `YELLOW` initiation** each (`_next_road = 1`), both of which were retargeted in-place to the genuine Road 4 ambulance before `ALL-RED` completed. **`0` false emergency `GREEN` grants** and **`0` conflicting `GREEN` phases** occurred.
- **Aggregate across all 20 trials:** `3` false emergency confirmations, `2` false preemption requests, `2` false `YELLOW` initiations, **`0` false emergency `GREEN` grants**, and **`0` conflicting `GREEN` phases**.

---

## 3. Part B — Optimized Trials 01 & 02 Missing Road 4 `YELLOW` Lifecycle

Runtime lifecycle tracing ([scratch/trace_part_b.py](file:///d:/uhv%20model/scratch/trace_part_b.py)) reproduced the exact sequence when Road 1 confirms an `APPROACHING` false positive shortly before Road 4 confirms:

1. `0.00s`: `SignalStateMachine` starts normal `GREEN -> YELLOW` (`3.01s`) -> `ALL_RED_CLEARANCE` (`2.05s`) -> `GREEN (Road 2)` at `5.06s`.
2. `6.10s`: Road 1 confirms `APPROACHING` (`cat=102`, false positive) -> `request_transition(1, EMERGENCY_PREEMPTION)` -> `FSM_TRANS: GREEN -> YELLOW (next=1)` at `6.12s`.
3. `8.08s`: Road 4 ambulance confirms `APPROACHING` (`cat=100`, `conf=0.905`) -> `request_transition(4, EMERGENCY_PREEMPTION) -> True` **while `fsm.state` is already `YELLOW`** -> updates `fsm._next_road` from `1` to `4` **in-place** without a new `GREEN -> YELLOW` state change.
4. `9.16s`: `FSM_TRANS: YELLOW -> ALL_RED_CLEARANCE (next=4)` (`6.12s + 3.04s`).
5. `11.19s`: `FSM_TRANS: ALL_RED_CLEARANCE -> GREEN (active=4)` — **Road 4 completed emergency preemption cleanly** (`12` total transitions, `min YELLOW >= 3.004s`, `min ALL-RED >= 2.022s`, `0` false preemptions).

| Trial ID | `T0->T2` (ms) | `T0->T4` (ms) | `T0->T5_YELLOW` | R1 Confirmed | Transitions | Classification |
|---|---:|---:|---:|---:|---:|---|
| `optimized_on_01` | 655.3 | 656.9 | `null` | 1 | 12 | **`PREEMPTION_COMPLETED` + `SIGNAL_INSTRUMENTATION_MISSING`** |
| `optimized_on_02` | 753.6 | 756.2 | `null` | 1 | 12 | **`PREEMPTION_COMPLETED` + `SIGNAL_INSTRUMENTATION_MISSING`** |

*Root Cause:* `step7_trial_worker.py` only recorded `T5_YELLOW_ns` when `fsm.state != prev_state` (`GREEN -> YELLOW`), missing in-place `_next_road = 4` retargeting while already in `YELLOW`.

---

## 4. Part C — `T0A` and `T1` Instrumentation Audit

- **Finding:** `T0A_ns == T1_ns` in all `20/20` trials (`100%`).
- **Root Cause (`INSTRUMENTATION_DEFECT`):** In [detection/dual.py](file:///d:/uhv%20model/detection/dual.py#L376-L389), `_detect_direct_ort()` decodes `raw_dets` at `0.15` (line 377) and activates `_road_high_freq_until` internally, **but filters `emergency_dets` at `self.emergency_conf` (`0.60`) at line 388 before returning** from `detector.detect()`. Because `step7_trial_worker.py` wrapped `detector.detect()` rather than `_decode_ort_output()`, `0.15 <= score < 0.60` detections were never visible to the hook.
- **Direct ONNX Proof:** Decoding `best.onnx` on `road4.mp4` frames `436–440` confirms sub-threshold scores `[0.383, 0.399, 0.537, 0.567]` precede frame `440` (`0.733`).
- **Historical Reconstruction:** Raw `0.15..0.60` detections were not persisted in the 20 original trials; `T0A` in `STEP7_BENCHMARK_RAW_RUNS.json` represents the `>= 0.60` return boundary of `detector.detect()` and cannot be retroactively reconstructed without a rerun.

---

## 5. Part D — Recalculated Summary Statistics

Independent recalculation in [STEP7A_RECALCULATED_SUMMARY.json](file:///d:/uhv%20model/audit/emergency_optimization/STEP7A_RECALCULATED_SUMMARY.json) matches [STEP7_BENCHMARK_SUMMARY.json](file:///d:/uhv%20model/audit/emergency_optimization/STEP7_BENCHMARK_SUMMARY.json) with **0 mismatches** across all metrics (`control_off` `n=4/10` confirmed, `3/10` Loop-1, `6/10` timeouts; `optimized_on` `10/10` confirmed, `10/10` Loop-1, `0/10` timeouts).

---

## 6. Production Files Modified & Regression Results

- **Production source files modified:** **0** (all three findings are model false-positive / benchmark instrumentation behaviors, not production control/tracking bugs).
- **Targeted suites (`44` tests):** `test_step6a_verification_hardening.py` (18) + `test_step6b_integration_hardening.py` (4) + `test_step6b_hardening_A_B.py` (22) = **44 passed, 0 failed** in `9.64s`.
- **Full regression suite (`tests/`):** **369 passed, 0 failed** (exit code `0`).

---

## 7. Remaining Uncertainties & Final Step 7 Closure Status

| Finding | Final Closure Status |
|---|---|
| **Road 1 `APPROACHING` events** | **Ground truth verified / False positives identified** (`best.onnx` full-frame `cat=102` hallucination on `road1.mp4`: `3` false emergency confirmations, `2` false preemption requests & false `YELLOW` initiations, `0` false emergency `GREEN` grants, `0` conflicting `GREEN` phases) |
| **Missing Road 4 `YELLOW` (`optimized_on_01`, `02`)** | **Legitimate superseded/retargeted `YELLOW` + Instrumentation defect** (`PREEMPTION_COMPLETED` / `SIGNAL_INSTRUMENTATION_MISSING`) |
| **`T0A` / `T1` identical values** | **Instrumentation defect identified** (`detector.detect()` returns `>= 0.60` only; raw `0.15..0.60` `T0A` not reconstructible from original 20-run logs) |

**Closure Recommendation:** Step 7 conclusions (**100% Loop-1 confirmation**, **92.6% mean alert latency reduction**, **100% signal safety**) remain valid and closed with the documented caveats above. **Stopped before Step 8.**
