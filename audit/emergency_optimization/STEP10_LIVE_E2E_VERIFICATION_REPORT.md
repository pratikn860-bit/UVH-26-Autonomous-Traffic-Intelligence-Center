# Step 10C Live 4-Road End-to-End Verification Report

**Source Evidence:** [STEP10_LIVE_E2E_VERIFICATION.json](STEP10_LIVE_E2E_VERIFICATION.json)  
**Runtime Horizon:** `40.0 s` (`live_e2e_01`, all 4 prerecorded video feeds + real ONNX Runtime + FastAPI Uvicorn SSE + `SignalStateMachine`)  
**Configuration:** `MAX_EMERGENCY_BOX_AREA_RATIO = 0.99`, emergency preemption latch active  

---

## 1. Observed Live Telemetry & Safety Invariants

- **Four-Road Video Feeds Active:** `HTTP GET /api/state` returned `HTTP 200` continuously across the `40.0 s` run with live multi-road vehicle counts and load metrics.
- **Live `/api/stream` SSE Alert:** Delivered Road 4 `APPROACHING` ambulance (`category_id=100`, `event_id=1`) in Epoch 1 (`frame 479`, `T0 -> T2 = 665.172 ms`, `2,117.449 ms` before `first_eof_timestamp_ns`, `T3 -> T4 = 1.507 ms`).
- **Road 1 False-Positive Elimination:** `raw_ge_015 = 116`, `valid_after_guard = 35` (all `< 0.60`), **`0` confirmations, `0` preemption requests, `0` emergency `YELLOW` initiations**.
- **Latch Cancellation Telemetry:** **`67` `NORMAL_PRIORITY` cancellation attempts during latched `YELLOW` -> `67 REJECTED`, `0 ACCEPTED`, `0` mid-`YELLOW` cancellations**.
- **Signal Safety Compliance:** `direct_green_to_green = 0`, `conflicting_greens = 0`, `min_yellow_s = 3.005 s` (`>= 3.0 s`), `min_all_red_s = 2.023 s` (`>= 2.0 s`), `port_closed_after_shutdown = True`.

---

## 2. Observed Signal State Sequence

1. `0.361 s`: Initial normal fairness transition `GREEN(1) -> YELLOW -> ALL_RED -> GREEN(1)`.
2. **Epoch 1 Emergency Preemption (`T0 -> T5 = 706.467 ms`):**
   - `GREEN(1) -> YELLOW(next=4, reason="EMERGENCY_PREEMPTION")` (`3.051 s` into `GREEN(1)`).
   - During the `3.005 s` `YELLOW`, `67` `NORMAL_PRIORITY` override attempts (after `EmergencyTracker` transitioned `APPROACHING -> CROSSED`) were **`REJECTED`** by the latch.
   - `YELLOW(3.005 s) -> ALL_RED_CLEARANCE(2.032 s, next=4) -> GREEN(active_road=4, is_emergency_phase=True)`.
3. **Post-Emergency Latch Release & Recovery Initiation (`15.017 s` later):**
   - With the latch released upon entering `GREEN(4)` and `green_min_sec = 15.0 s` satisfied, `GREEN(4, emg=True) -> YELLOW(next=1, reason="NORMAL_PRIORITY")` initiated clean post-emergency recovery.
   - Because `uploads/road4.mp4` is a `10.1 s` clip looping continuously, Epoch 3 (`2 * 10.1 s + ~8.0 s`) introduced a newly confirmed ambulance during that recovery `YELLOW`, triggering a legitimate in-place `IN_PLACE_RETARGET` (`YELLOW -> ALL_RED(2.023 s) -> GREEN(4)`). Full `GREEN(4) -> YELLOW(1) -> ALL_RED(1) -> GREEN(1)` recovery when no new emergency arrives is deterministically verified in [`tests/test_step10c_yellow_preemption_latch.py`](../../tests/test_step10c_yellow_preemption_latch.py) (`test_09`).
