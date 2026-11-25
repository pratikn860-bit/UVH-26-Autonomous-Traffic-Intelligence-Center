# STEP 7A — TERMINOLOGY CORRECTION

**Branch:** `feature/step8-final-release-verification`  
**Base Commit:** `e824a97` (`feature/step7a-closure-audit`)  
**Date:** 2026-11-25  

---

## 1. Purpose of Correction

In the original Step 7 ([STEP7_FINAL_BENCHMARK_REPORT.md](file:///d:/uhv%20model/STEP7_FINAL_BENCHMARK_REPORT.md)) and initial Step 7A ([STEP7A_BENCHMARK_CLOSURE_AUDIT.md](file:///d:/uhv%20model/STEP7A_BENCHMARK_CLOSURE_AUDIT.md)) reports, the unqualified phrase **"zero false preemptions"** was used because `SignalStateMachine` never granted `GREEN` to Road 1 (`false_preemptions_r1_3 = 0`).

However, lifecycle tracing in Step 7A proved that in `optimized_on_01` and `optimized_on_02`, Road 1's false confirmation *did* trigger a preemption request and initiate `YELLOW` clearance (`_next_road = 1`), before the genuine Road 4 ambulance arrived and retargeted `_next_road` in-place to `4`. Therefore, distinguishing the five preemption stages is necessary for technical precision.

---

## 2. Canonical Five-Stage Definitions

1. **`False emergency confirmation`:** A non-emergency vehicle is confirmed as an emergency (`APPROACHING`).
2. **`False preemption request`:** A false confirmation triggers an emergency preemption request to the signal controller.
3. **`False YELLOW initiation`:** A false preemption request initiates `YELLOW` clearance.
4. **`False emergency GREEN grant`:** `GREEN` is actually granted to an incorrectly identified emergency road.
5. **`Conflicting GREEN phases`:** Two incompatible roads receive `GREEN` simultaneously.

---

## 3. Clarified Statements Across Step 7 / Step 7A

| Original Unqualified Statement | Corrected Precise Statement |
|---|---|
| `"0 false preemptions"` (Step 7 & initial Step 7A) | **`3` false emergency confirmations** (`control_off_05`, `optimized_on_01`, `optimized_on_02`); **`2` false preemption requests** and **`2` false `YELLOW` initiations** (`optimized_on_01`, `optimized_on_02`, both retargeted in-place to Road 4 before `ALL-RED`); **`0` false preemption requests / `YELLOW` initiations** in `control_off_05` (`published_count = 0`); **`0` false emergency `GREEN` grants** and **`0` conflicting `GREEN` phases** across all 20 trials. |

All original raw Step 7 timestamps, confidence scores, and summary statistics remain **100% unmodified**.
