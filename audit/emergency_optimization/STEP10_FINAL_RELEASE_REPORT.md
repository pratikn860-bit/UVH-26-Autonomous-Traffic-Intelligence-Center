# Step 10B Final Release Gate Report (`feature/step10-complete-working-project`)

**Branch:** `feature/step10-complete-working-project`  
**Main Baseline (untouched):** `9633bff` (`v1.0.1-uvh26-prototype`)  
**Release Decision:** **`HOLD_MERGE_AND_HOLD_V1_1_0_TAG`**  

---

## 1. Gate E Checklist Evaluation

| # | Gate E Condition | Measured Result | Status |
|---|---|---|---|
| 1 | Production changes restricted solely to `detection/dual.py` (`MAX_EMERGENCY_BOX_AREA_RATIO = 0.99`) + tests/README/audit reports | Verified (`detection/dual.py`, `tests/test_step10_fullframe_guard.py`, `README.md`, `audit/emergency_optimization/STEP10_*`) | **PASS** |
| 2 | Road 1 ONNX scan (`383` frames): `0` accepted `>=0.60`, `0` confirmations, `0` preemptions, `0` `YELLOW`s | `0` accepted `>=0.60`, `280` rejected, `0` confirmed, `0` preemptions, `0` `YELLOW`s | **PASS** |
| 3 | Road 4 ONNX scan (`606` frames): genuine close-up ambulance detections accepted | `71/71` qualifying `>=0.60` (`187/187` `>=0.15`) accepted, `0` rejected, `3` confirmed tracks, visually verified `TRUE_POSITIVE` | **PASS** |
| 4 | Sequential 5-trial pre-guard vs post-guard parity: `5/5` Epoch 1 before EOF, `0` timeouts, no material degradation | `5/5` Epoch 1 (`T2_to_first_eof >= 1,405.95 ms`), `0` timeouts, median `T0->T2 = 743.8 ms` (`+210.4 ms`), `NO_MATERIAL_DEGRADATION_OBSERVED` | **PASS** |
| 5 | Zero Road 1 false confirmations, preemptions, or emergency `YELLOW`s across parity & E2E | `0` Road 1 confirmations / preemptions / emergency `YELLOW`s across all `6` post-guard runs (vs `3` conf / `75` reqs / `2` emergency `YELLOW`s pre-guard) | **PASS** |
| 6 | Gate D Live 4-Road E2E completes emergency-initiated preemption (`GREEN(other) -> YELLOW(4) -> ALL_RED(4) -> GREEN(4)`) -> clearance -> recovery -> clean shutdown | Road 1/SSE/API/`min_yellow=3.003s`/`min_all_red=2.034s`/shutdown passed, **BUT Epoch 3 emergency `YELLOW(next=4)` cancelled mid-`YELLOW` to Road 2 (`mid_yellow_road4_preemption_cancelled = 1`)** due to pre-existing `CROSSED` + `SignalStateMachine` `_next_road` overwrite in `YELLOW` | **FAIL** |
| 7 | Zero `direct_green_to_green` and zero `conflicting_greens` across all runs | `0` across all `11` runs (`5` pre + `5` post + `1` E2E) | **PASS** |
| 8 | Guard unit/integration tests pass (`tests/test_step10_fullframe_guard.py`) | `8/8 passed` (`3.03 s`) | **PASS** |
| 9 | Full regression suite & Step 6A/6B hardening suites pass | `44/44 passed` (`9.90 s`), `377/377 passed` (`28.49 s`), `0` failed, `0` skipped | **PASS** |
| 10 | External asset SHA-256 verification (`7/7`) & existing tags/history untouched | `7/7 [OK]` in worktree and main repo; `main` @ `9633bff` (`v1.0.1-uvh26-prototype`) and `v1.0-uvh26-prototype` (`5f90edd`) preserved | **PASS** |

---

## 2. Engineering Conclusion & Recommended Next Step

- **Geometric Guard (`0.99`) Is Verified Complete:** Recalibrating `MAX_EMERGENCY_BOX_AREA_RATIO` from `0.85` to `0.99` completely resolves Step 10's close-up recall regression on `road4.mp4` (`71/71` qualifying frames preserved, `5/5` Epoch 1 confirmations, `0` timeouts) while eliminating `100%` of Road 1 full-frame `cat=102` false confirmations/preemptions across all ONNX scans and live trials.
- **Why Gate E Holds `main` Merge & `v1.1.0-uvh26-prototype`:** Gate D transition-level verification exposed a **pre-existing** defect in `control/signal_state_machine.py` + `tracking/emergency_tracker.py` + `decision/emergency_manager.py`: when `EmergencyTracker` transitions a track from `APPROACHING -> CROSSED` (`frames_since_match > 5`) before a `3.0s` `YELLOW` finishes (`~60%` rate in both `9633bff` (`7` mid-`YELLOW` cancellations) and `0.99` (`7` parity + `1` E2E)), `SignalStateMachine.request_transition()` permits `NORMAL_PRIORITY` to overwrite `_next_road = 4` back to a fairness road mid-`YELLOW`. Because Step 10B explicitly restricts production code edits strictly to `detection/dual.py`, fixing that control/tracker handoff is out of scope for Step 10B.
- **Next Action:** Preserve `feature/step10-complete-working-project` with all Step 10B evidence committed, keep `main` at `9633bff` (`v1.0.1-uvh26-prototype`), and address the mid-`YELLOW` emergency `_next_road` lock in a focused follow-up step before re-running Gate D and releasing `v1.1.0-uvh26-prototype`.
