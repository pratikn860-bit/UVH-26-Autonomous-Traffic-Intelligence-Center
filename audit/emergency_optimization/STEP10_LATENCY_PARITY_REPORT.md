# Step 10C Latency Parity Report (`9633bff` Historical Reference vs. Step 10C Latch + `0.99` Guard)

**Source Data:** [STEP10_LATENCY_PARITY_RESULTS.json](STEP10_LATENCY_PARITY_RESULTS.json)  
**Execution Mode:** Sequential (`1` trial at a time, alternating `pre_0i` on detached `9633bff` reference and `post_0i` on Step 10C, `25s` horizon per trial)  
**Flags:** `UVH26_IMMEDIATE_EMERGENCY_PUBLICATION=true`, `UVH26_EMERGENCY_CANDIDATE_BURST=true`  
**Statistical Caveat:** With `n = 5` trials per condition on CPU ONNX Runtime, statistical significance is **not** claimed.

---

## 1. Aggregate Summary (`n = 5` per condition)

| Metric | Historical Pre-Guard/Pre-Latch (`9633bff`) | Step 10C (`0.99` Guard + Latch) |
|---|---|---|
| **First-Pass Epoch 1 Confirmed (before `first_eof_timestamp_ns`)** | `5 / 5` (`100%`) | **`5 / 5` (`100%`)** (`T2_to_first_eof = 1,444.98..2,175.25 ms`) |
| Timeouts | `0` | **`0`** |
| **Road 4 Emergency `GREEN` Activations (`T5_GREEN_ns != null`)** | `5 / 5` (two via Road 1/fairness interference) | **`5 / 5` (`100%`)** |
| **Mid-`YELLOW` Emergency-Target Cancellations** | `0` (`2` accepted overrides in `pre_01`) | **`0`** (**`207 / 207` `NORMAL_PRIORITY` attempts `REJECTED`**) |
| **Road 1 False Confirmations / Preemption Reqs / Emergency `YELLOW`s** | `5` / `181` / `5` | **`0` / `0` / `0`** |
| Median `T0 -> T0A_RAW` / `T0A_VALID` (ms) | `518.086` / `518.086` | `618.249` / `618.249` |
| Median `T0 -> T1` (ms) | `570.421` | `622.100` |
| Median `T0 -> T2` Confirmation (ms) | `668.742` (`mean 695.713`) | `731.680` (`mean 834.403`, diff `+62.938 ms`) |
| Median `T0 -> T3` DecisionStore (ms) | `668.944` | `732.130` |
| Median `T0 -> T4` Live SSE (ms) | `673.745` | `735.984` |
| Median `T3 -> T4` SSE Wakeup (ms) | `3.918` (`mean 4.786`) | `3.339` (`mean 3.155`) |
| Median `T0 -> T5_YELLOW` (ms) | `713.821` (`n=5`) | `772.624` (`n=4`; `post_03` already Road 4 `GREEN`) |

**Parity Classification:** `NO_MATERIAL_DEGRADATION_OBSERVED` (`5/5` Epoch 1 first-pass confirmed, `5/5` Road 4 `GREEN` granted, `0` timeouts, `0` mid-`YELLOW` cancellations, median `T0 -> T2` diff `+62.94 ms`).

---

## 2. Per-Trial Step 10C Evidence (`post_01`..`post_05`)

| Trial | Epoch | Confirm Frame | `T0 -> T2` (ms) | `T2 -> first_eof` (ms) | `GREEN(4)` Granted? | Cancel Attempts (`REJECTED` / `ACCEPTED`) | Mid-`YELLOW` Cancels |
|---|---|---|---|---|---|---|---|
| `post_01` | `1` | `483` | `731.680` | `2,050.457` | **`True`** | `42` (`42` / `0`) | **`0`** |
| `post_02` | `1` | `476` | `607.118` | `2,175.248` | **`True`** | `47` (`47` / `0`) | **`0`** |
| `post_03` | `1` | `483` | `730.134` | `2,051.114` | **`True`** (already `GREEN`, recovered in `20,400.5 ms`) | `0` (`0` / `0`) | **`0`** |
| `post_04` | `1` | `520` | `1,335.759` | `1,444.980` | **`True`** | `59` (`59` / `0`) | **`0`** |
| `post_05` | `1` | `486` | `767.326` | `2,014.179` | **`True`** | `59` (`59` / `0`) | **`0`** |
