# Step 10C Final Release Report — `v1.1.0-uvh26-prototype`

**Branch:** `feature/step10-complete-working-project`  
**Release Tag:** `v1.1.0-uvh26-prototype` (on `main` after fast-forward merge)  
**Release Decision:** **`APPROVE_MERGE_AND_TAG_V1_1_0`**  

---

## 1. Release Gate Verification Matrix

| # | Gate Requirement | Measured Result | Status |
|---|---|---|---|
| 1 | `MAX_EMERGENCY_BOX_AREA_RATIO = 0.99` in `detection/dual.py`; Road 1 `0` accepted `>=0.60`, Road 4 `71/71` accepted | Road 1: `0` `>=0.60`, `0` confirmed; Road 4: `71/71` accepted, `0` rejected, `3` confirmed | **PASS** |
| 2 | Emergency preemption latch in `control/signal_state_machine.py` across `YELLOW -> ALL_RED -> GREEN` | Implemented `_emergency_preemption_latched` + `emergency_preemption_latched` property | **PASS** |
| 3 | All 14 deterministic latch regression tests pass (`tests/test_step10c_yellow_preemption_latch.py`) | `14 / 14 passed` | **PASS** |
| 4 | Sequential 5-trial parity: `5/5` first-pass confirmations, `5/5` Road 4 `GREEN`s, `0` mid-`YELLOW` cancellations, `0` Road 1 FPs | `5/5` Epoch 1 (`T2_to_first_eof >= 1,444.98 ms`), `5/5` `GREEN(4)`, `0` mid-`YELLOW` cancellations (`207/207` `REJECTED`), `0` Road 1 FPs | **PASS** |
| 5 | 40s Live 4-Road E2E: active 4-road feeds, `/api/state`, `/api/stream` SSE, actual Road 4 emergency `GREEN(4)`, recovery initiation, clean shutdown | `40` `/api/state` `200`s, SSE `1.507 ms`, `GREEN(1)->YELLOW(4)->ALL_RED(4)->GREEN(4)` (`67/67` `REJECTED`), recovery `YELLOW(next=1)` initiated after `15.017 s`, `port_closed_after_shutdown=True` | **PASS** |
| 6 | Signal safety compliance: `YELLOW >= 3.0s`, `ALL-RED >= 2.0s`, `0` direct `GREEN->GREEN`, `0` conflicting greens | `min_yellow_s = 3.005 s`, `min_all_red_s = 2.023 s`, `0` violations across all runs | **PASS** |
| 7 | Step 10 guard + Step 6A/6B hardening + full regression suite pass (`0` failures) | `22/22` (`3.09 s`), `44/44` (`10.85 s`), **`391/391 passed` (`27.85 s`)** | **PASS** |
| 8 | External asset SHA-256 verification (`7/7`) & prior tags preserved | `7/7 [OK]`; `v1.0-uvh26-prototype` (`5f90edd`) and `v1.0.1-uvh26-prototype` (`9633bff`) intact | **PASS** |

---

## 2. Prototype Scope Disclaimer

This is a **prerecorded-video software prototype** (`uploads/road1.mp4`–`road4.mp4` running on CPU ONNX Runtime). It is **not** certified for direct physical control of real-world traffic signals.
