# Step 10B Latency Parity Report (`9633bff` Pre-Guard vs. Step 10B `0.99` Post-Guard)

**Source Data:** [STEP10_LATENCY_PARITY_RESULTS.json](STEP10_LATENCY_PARITY_RESULTS.json)  
**Execution Mode:** Sequential (`1` trial at a time, alternating `pre_0i` on detached `9633bff` worktree and `post_0i` on `feature/step10-complete-working-project` `@ 0.99`, `25s` horizon per trial)  
**Flags:** `UVH26_IMMEDIATE_EMERGENCY_PUBLICATION=true`, `UVH26_EMERGENCY_CANDIDATE_BURST=true`  
**Statistical Caveat:** With `n = 5` trials per condition on CPU ONNX Runtime, statistical significance is **not** claimed.

---

## 1. Gate B & Gate C Aggregate Summary (`n = 5` per condition)

| Metric | Pre-Guard (`9633bff`) | Post-Guard (`0.99`) | Delta (`Post - Pre`) |
|---|---|---|---|
| **First-Pass Epoch 1 Confirmed (before `first_eof_timestamp_ns`)** | **`5 / 5` (`100%`)** | **`5 / 5` (`100%`)** | `0` (`NO_DEGRADATION`) |
| Timeouts | `0` | `0` | `0` |
| Median `T0 -> T0A_RAW` (ms) | `410.267` | `392.853` | `-17.414` |
| Median `T0 -> T0A_VALID` (ms) | `410.267` | `392.853` | `-17.414` |
| Median `T0 -> T1` (ms) | `441.541` | `646.575` | `+205.034` |
| Median `T0 -> T2` Confirmation (ms) | `533.422` (`mean 733.972`) | `743.778` (`mean 828.925`) | `+210.356` (`mean +94.953`) |
| Median `T0 -> T3` DecisionStore (ms) | `533.854` | `743.999` | `+210.145` |
| Median `T0 -> T4` Live SSE (ms) | `536.558` | `746.094` | `+209.536` |
| Median `T3 -> T4` SSE Wakeup (ms) | `2.794` (`mean 3.281`) | `2.095` (`mean 1.941`) | `-0.699` |
| Median `T0 -> T5_YELLOW` (ms) | `563.989` (`n=5`) | `761.680` (`n=4`; `post_05` already Road 4 `GREEN`) | `+197.691` |
| **Road 1 False Confirmations (`>= 0.60`)** | **`3`** (`pre_01..05`) | **`0`** | **`-3` (`100%` eliminated)** |
| **Road 1 Emergency Preemption Requests** | **`75`** | **`0`** | **`-75` (`100%` eliminated)** |
| **Road 1 Emergency `YELLOW` Initiations (Gate B strict attribution)** | **`2`** | **`0`** | **`-2` (`100%` eliminated)** |
| Normal Fairness `YELLOW -> Road 1` (Gate B separated) | `0` | `1` (`post_05`) | N/A (benign fairness switch) |
| **Mid-`YELLOW` Road 4 Preemption Cancellations (pre-existing Signal/Tracker bug)** | **`7`** | **`7`** | `0` (unchanged by `0.99`) |
| Road 4 `GREEN` Granted Count (`T5_GREEN_ns != null`) | `2 / 5` | `2 / 5` | `0` |

**Parity Classification:** `NO_MATERIAL_DEGRADATION_OBSERVED` (`5/5` Epoch 1 first-pass confirmed before `first_eof_timestamp_ns`, `0` timeouts, median `T0 -> T2` diff `+210.4 ms` within CPU variance).

---

## 2. Gate C — Per-Trial First-Pass & EOF Margin Evidence

Every single post-guard (`0.99`) trial confirmed the Road 4 ambulance in **Playback Epoch `1`** at least `1,405.95 ms` **before** `first_eof_timestamp_ns`:

| Trial | Epoch | Confirm Frame | `T0 -> T2` (ms) | `T2 -> first_eof` (ms) | First-Pass Valid? | Road 4 `GREEN` Reached? | Mid-`YELLOW` Cancels |
|---|---|---|---|---|---|---|---|
| `pre_01` | `1` | `526` | `1433.988` | `1347.362` | `True` | `True` | `0` |
| `pre_02` | `1` | `467` | `451.912` | `2323.130` | `True` | `False` | `2` |
| `pre_03` | `1` | `470` | `510.457` | `2271.600` | `True` | `True` | `1` |
| `pre_04` | `1` | `471` | `533.422` | `2248.187` | `True` | `False` | `2` |
| `pre_05` | `1` | `484` | `740.082` | `2040.654` | `True` | `False` | `2` |
| `post_01` | `1` | `522` | `1379.027` | `1405.950` | **`True`** | `False` | `2` |
| `post_02` | `1` | `485` | `753.155` | `2028.188` | **`True`** | `False` | `2` |
| `post_03` | `1` | `484` | `743.778` | `2037.565` | **`True`** | `True` | `1` |
| `post_04` | `1` | `474` | `567.463` | `2214.532` | **`True`** | `False` | `2` |
| `post_05` | `1` | `481` | `701.201` | `2080.045` | **`True`** | `True` (already `GREEN`) | `0` |

---

## 3. Pre-Existing Mid-`YELLOW` Cancellation Finding (Equal Across `9633bff` and `0.99`)

Across both `pre_guard` (`7` occurrences) and `post_guard` (`7` occurrences), when Road 4 is not already active `GREEN`, `EMERGENCY_PREEMPTION` triggers `GREEN -> YELLOW (_next_road = 4)` with a `3.0s` `YELLOW` clearance period. Because `uploads/road4.mp4` only has `~1.0–1.6s` of visible ambulance remaining after `T2` before exiting (`frames_since_match > 5` triggers `APPROACHING -> CROSSED` in `tracking/emergency_tracker.py`), `EmergencyManager.resolve_signal_decision()` (which filters to `event.state == "APPROACHING"`) reverts to `NORMAL_PRIORITY` before the `3.0s` `YELLOW` expires, and `SignalStateMachine.request_transition()` (`if self._state == YELLOW: self._next_road = target_road`) overwrites `_next_road = 4` back to the fairness road mid-`YELLOW`.
