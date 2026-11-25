# STEP 7 — Instrumentation Notes

**Benchmark Branch:** `feature/step7-benchmark` (`6e63d08`)  
**Clock Source:** `time.monotonic_ns()` for all wall-clock milestones (`T0`, `T0A`, `T1`, `T2`, `T3`, `T4`, `T5_YELLOW`, `T5_ALL_RED`, `T5_GREEN`), strictly separated from `clock.now()` / source-video timestamps.

---

## 1. Instrumentation Hook Points (Zero Production Behavior Modification)

All hooks were installed dynamically inside the standalone benchmark worker ([scratch/step7_trial_worker.py](file:///d:/uhv%20model/scratch/step7_trial_worker.py)) as pure observation wrappers delegating directly to the unmodified production methods:

| Milestone / Metric | Hook Target | Lifecycle Boundary | Overhead / Behavior Impact |
|---|---|---|---|
| **`T0` & `T0_confirm_epoch`** | `pipe.decoded_frame_counts` (`_TrackedFrameCounts` dict subclass) | `__setitem__(4, val)` inside `VideoPipeline._decoder_loop` right after frame decode and **before** `LatestFrameBuffer` capacity drop check | Records `time.monotonic_ns()` when `((val - 1) % 606) + 1 == 440` |
| **`T0A`, `T1`, inference duration, cadence** | `detector.detect(frame, road_id, skip_traffic)` | Wraps `DualInferenceDetector.detect` | Records `t_start_ns` / `t_end_ns`, `emg_turns`, `traffic_turns`, `skip_traffic_turns`, `T0A` (`score >= 0.15`), `T1` (`score >= 0.60`) |
| **Scheduler & fairness metrics** | `pipe._select_next_road(current_time)` | Wraps `VideoPipeline._select_next_road` | Samples ready road waits (`>= 0.80s` Tier 2, `>= 1.20s` Tier 0), Roads 1–3 eligibility-to-start, inter-service intervals, and Road 4 burst counts |
| **`T2` (`APPROACHING` confirmation)** | `pipe.process_workers[r].emergency_tracker.update(...)` | Wraps `EmergencyTracker.update` for `r in (1..4)` | Records `time.monotonic_ns()` on first `APPROACHING` `EmergencyEvent` for Road 4; counts confirmations for Roads 1–3 |
| **`T3` (`DecisionStore` publication)** | `store.publish_immediate_emergency(event)` & `store.publish(decision)` | Wraps `DecisionStore` publication methods | Records `time.monotonic_ns()` when Road 4 `APPROACHING` is published via immediate path (`optimized_on`) or decision path (`control_off`) |
| **`T4` (SSE subscriber receipt)** | Independent `httpx.AsyncClient` on `http://127.0.0.1:{ephemeral_port}/api/stream` | Real Uvicorn ASGI server in daemon thread + real HTTP SSE stream | Records `time.monotonic_ns()` on first parsed `data:` JSON payload containing `road_id == 4` |
| **`T5_YELLOW`, `T5_ALL_RED`, `T5_GREEN` & safety** | `fsm.tick(now, mode)` | Wraps `SignalStateMachine.tick` inside `control/main_loop.py` | Records state transitions, phase durations (`YELLOW >= 3.0s`, `ALL-RED >= 2.0s`), `direct_green_to_green`, `false_preemptions_r1_3` |
| **CPU & RSS memory** | `psutil.Process(os.getpid())` | 0.5s background sampler thread | Captures raw multi-core CPU % (`12` logical cores), normalized CPU %, and RSS MB |

---

## 2. Measured Instrumentation Overhead

Summed `time.monotonic_ns()` time spent inside all wrapper bookkeeping across each 62-second trial:
- **`control_off` (10 trials):** mean = **117.521 ms** per 62s trial (`0.19%` of wall time; min `109.2 ms`, max `131.5 ms`).
- **`optimized_on` (10 trials):** mean = **136.479 ms** per 62s trial (`0.22%` of wall time; min `126.4 ms`, max `150.7 ms`).

---

## 3. Control (`control_off`) vs. Optimized (`optimized_on`) Hook Parity

Both configurations executed the exact same wrapper code in `scratch/step7_trial_worker.py` against `6e63d08`. The only difference between the two groups was the two environment feature flags (`UVH26_IMMEDIATE_EMERGENCY_PUBLICATION` and `UVH26_EMERGENCY_CANDIDATE_BURST` set to `false` vs. `true`).
