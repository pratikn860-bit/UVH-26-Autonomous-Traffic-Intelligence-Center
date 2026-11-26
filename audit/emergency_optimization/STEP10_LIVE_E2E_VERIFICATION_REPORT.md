# Step 10B Live 4-Road End-to-End Verification Report (Gate D)

**Source Evidence:** [STEP10_LIVE_E2E_VERIFICATION.json](STEP10_LIVE_E2E_VERIFICATION.json)  
**Runtime Horizon:** `40.0 s` (`live_e2e_01`, all 4 prerecorded video feeds + real ONNX Runtime + FastAPI Uvicorn SSE + `SignalStateMachine`)  
**Guard Setting:** `MAX_EMERGENCY_BOX_AREA_RATIO = 0.99`  

---

## 1. Observed Pipeline, API & SSE Telemetry

- **Four-Road Video Decoding (`decoded_frame_counts` / `playback_epochs`):**
  - Road 1: `1,020` frames (`epoch 3`)
  - Road 2: `1,637` frames (`epoch 1`)
  - Road 3: `1,219` frames (`epoch 3`)
  - Road 4: `2,443` frames (`epoch 5`)
- **HTTP `/api/state`:** `40` snapshots returned `HTTP 200` with live multi-road vehicle counts/densities (`Road 1`: `count=16`, `Road 4`: `count=1`, `Road 3`: `count=12` in final snapshot).
- **Real `/api/stream` SSE Alert Delivered:**
  - `event_id = 1`, `track_id = 1`, `type = "ambulance"`, `category_id = 100`, `confidence = 0.8692`, `road_id = 4`, `state = "APPROACHING"`
  - `T0 -> T2` confirmation: **`1,325.927 ms`** (`Epoch 1`, `frame 519`, **`1,455.244 ms` before `first_eof_timestamp_ns`**; `T0_to_first_eof = 2,781.172 ms`)
  - `T3 -> T4` SSE delivery latency: **`2.750 ms`** (`T2 -> T4 = 3.040 ms`)
- **Road 1 False-Positive Audit (Gate B):**
  - `raw_ge_015 = 130`, `valid_after_guard = 43` (all `< 0.60`)
  - Confirmed Road 1 emergencies: **`0`**
  - Road 1 emergency preemption requests: **`0`**
  - Road 1 emergency `YELLOW` initiations: **`0`** (`0` normal fairness `YELLOW` to Road 1)
- **Safety & Shutdown Invariants:**
  - `direct_green_to_green`: **`0`**
  - `conflicting_greens`: **`0`**
  - `min_yellow_s`: **`3.003 s`** (`>= 3.0s`)
  - `min_all_red_s`: **`2.034 s`** (`>= 2.0s`)
  - `port_closed_after_shutdown`: **`True`**

---

## 2. Observed Signal State Machine Sequence & Gate D Finding

1. `0.295 s`: `GREEN (1) -> YELLOW -> ALL_RED -> GREEN (4)` via `NORMAL_PRIORITY` fairness selection.
2. `~8.7 s` (`T2`, Epoch 1 frame `519`): Road 4 ambulance confirmed (`cat=100`, `conf=0.8692`); because Road 4 was already active `GREEN`, it remained `GREEN` with `is_emergency_phase = True`.
3. `15.609 s` phase duration: `GREEN (4, is_emergency_phase=True) -> YELLOW (next=2) -> ALL_RED (next=2) -> GREEN (2)` (`T_RECOVERY` back to normal `GREEN` completed).
4. **Epoch 3 (`GREEN (2) -> YELLOW`, `T0 -> T5 = 21,552.3 ms`):**
   - `GREEN (2) -> YELLOW (next_road=4)` initiated via `EMERGENCY_PREEMPTION` (`source_road_id=4`, `category=100`).
   - **Pre-existing mid-`YELLOW` cancellation (`mid_yellow_road4_preemption_cancelled = 1`):** Before the `3.003 s` `YELLOW` completed, `EmergencyTracker` transitioned Road 4's track to `CROSSED` (`frames_since_match > 5`), causing `EmergencyManager` to return `NORMAL_PRIORITY (road=2)` and `SignalStateMachine.request_transition()` (`if self._state == YELLOW: self._next_road = target_road`) to overwrite `_next_road = 4 -> 2` mid-`YELLOW`, yielding `YELLOW -> ALL_RED_CLEARANCE (next_road=2) -> GREEN (2)`.
5. **Epoch 4 (`4.266 s` on Road 2):** Another `GREEN (2) -> YELLOW (next_road=4)` preemption was initiated just prior to the `40.0 s` shutdown.

**Gate D Conclusion:** Full false-positive elimination, SSE alerting, signal safety interlocks, and clean shutdown passed; however, **emergency-initiated preemption (`GREEN(other) -> YELLOW(4) -> ALL_RED(4) -> GREEN(4)`) failed to complete on Epoch 3 due to the pre-existing `CROSSED`/mid-`YELLOW` `_next_road` overwrite defect** (identical to `3/5` pre-guard `9633bff` trials).
