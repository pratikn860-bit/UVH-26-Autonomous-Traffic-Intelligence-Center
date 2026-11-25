# STEP 7 — FINAL 10-RUN COMPARATIVE FOUR-ROAD BENCHMARK & PERFORMANCE SIGN-OFF

**Branch:** `feature/step7-benchmark`  
**Optimized Commit:** `6e63d08` (`fix(UVH-26): harden rolling-window aging (A1-A2) and race-free SSE wakeup (B1-B3)`)  
**Historical Upstream Commit:** `4a22412` (`fix arxiv cite`)  
**Benchmark Date:** 2026-11-25  

---

## 1. Executive Summary

Across **20 independent 62-second four-road trials** (`10` `control_off` + `10` `optimized_on`, alternating paired execution) running real ONNX models (`UVH-26-MV-YOLOv11-S.onnx` + `best.onnx`), `VideoPipeline`, `EmergencyTracker`, `DecisionStore`, `SignalStateMachine`, `control_loop`, and a live `uvicorn` `/api/stream` SSE subscriber:

- **Loop-1 Confirmation Rate:** Improved from **30.0% (`3/10`)** in `control_off` (and **0.0% (`0/10`)** in the Step 3 pre-Step 5 historical baseline) to **100.0% (`10/10`)** in `optimized_on`.
- **Confirmation Latency (`T0 -> T2`):** Mean dropped from **14,418.1 ms** (across `n=4` confirmed `control_off` trials; `6/10` timed out at `>62s`) to **1,061.5 ms** (`92.64%` mean reduction; median `935.5 ms` vs. `1,688.0 ms`, `44.58%` median reduction).
- **End-to-End SSE Alert Latency (`T0 -> T4`):** Mean dropped from **14,462.9 ms** (`n=4`) to **1,065.1 ms** (`92.64%` mean reduction; `n=10`), with **Publication-to-SSE (`T3 -> T4`)** dropping from **43.64 ms** (`p95 = 71.20 ms`) to **3.10 ms** (`p95 = 4.97 ms`, **`92.89%` mean reduction**).
- **Signal Safety:** **0** direct `GREEN -> GREEN` transitions, **0** conflicting greens, **0** false preemptions on Roads 1–3, `min YELLOW = 3.000s`, `min ALL-RED = 2.001s` across all 20 trials.
- **Regression Suite:** **369 passed, 0 failed** (`python -m pytest tests -q`, exit code `0`).

---

## 2. Git References & Baseline Discovery Transparency

| Reference | Hash | Role |
|---|---|---|
| `main` / upstream | `4a22412775adb6f97f22735647afee976b4638a0` | Upstream UVH-26 dataset/README commit (no application source files tracked in Git) |
| Step 5 | `79229f4ebb3ba028a60ee306f07a5e2adf497fc3` | Asymmetric surveillance, 4-tier scheduler, candidate validation |
| Step 6A | `4cca8abc12ceb4aea6f0fb115b2e0ba85d01b591` | Verification hardening (Issues A–D) |
| Step 6B | `d102dd9b00ae6327d2c27396853c36e6c7f2a41e` | Integration hardening + SSE wakeup + tracker filter |
| Pre-Step 7 (`HEAD` base) | `6e63d0838199c4323616411ccc8622231d0f3df0` | Rolling-window aging (A1–A2) + race-free SSE wakeup (B1–B3) |
| Step 7 Branch | `feature/step7-benchmark` | Branched cleanly from `6e63d08`; history preserved intact |

**Baseline Discovery (Mode B):** Read-only inspection confirmed `4a22412` tracked only dataset/README/weight metadata (no `control/`, `detection/`, `tracking/`, `dashboard/`), and no pre-Step 5 snapshot exists in Docker (daemon not running) or local backups. Per the Step 7 Unblock Directive, this benchmark executes **Mode B**:
1. **Direct Live Benchmark (20 trials):** `6e63d08 (control_off: Flags OFF)` vs. `6e63d08 (optimized_on: Flags ON)`. Note that `control_off` still retains Step 5's `cadence=2` traffic / `cadence=1` emergency optimization.
2. **Historical Pre-Step 5 Reference:** [STEP3_ROOT_CAUSE_ANALYSIS.md](file:///d:/uhv%20model/audit/emergency_optimization/STEP3_ROOT_CAUSE_ANALYSIS.md) (`0/10` Loop-1 confirmations, `8/10` pruned within `22s`, `2/10` confirmed on Loops 2–3 at `19.08s` and `20.20s`, `522.10 ms` mean 4-road cycle).

---

## 3. Environment & Workload Parity

- **OS:** `Windows-11-10.0.26300-SP0`
- **CPU:** `AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD` (`6` physical / `12` logical cores)
- **RAM:** `15.23 GB` | **GPU:** None (`CUDA: False`)
- **Software:** Python `3.14.3`, OpenCV `4.10.0`, ONNX Runtime `1.29.0` (`['AzureExecutionProvider', 'CPUExecutionProvider']`), PyTorch `2.11.0+cpu`
- **Runtime Config Parity:** Both configurations ran in isolated directories (`_bench_control/`, `_bench_optimized/`, removed before commit), fresh subprocess per trial, cold start from frame 0, `62.0s` fixed observation horizon, alternating paired order (`control_off_01`, `optimized_on_01`, ...).
  - `control_off`: `UVH26_IMMEDIATE_EMERGENCY_PUBLICATION=false`, `UVH26_EMERGENCY_CANDIDATE_BURST=false`
  - `optimized_on`: `UVH26_IMMEDIATE_EMERGENCY_PUBLICATION=true`, `UVH26_EMERGENCY_CANDIDATE_BURST=true`

---

## 4. Asset SHA-256 Verification

| Asset | Size (bytes) | SHA-256 |
|---|---:|---|
| `uploads/road1.mp4` | 1,012,431 | `fd14479af08056839abe9d23d3adc795886d11ac20cc79bc8512fe080afb2e7e` |
| `uploads/road2.mp4` | 137,573,187 | `142e720aff8c8f6791d345d5d3afd86b6bfd81e654b4cf73d95f7f673f2032dd` |
| `uploads/road3.mp4` | 1,176,433 | `491b472490f97def781129a4894f72ced3e48fd482d4b46e8cece247c5c8f297` |
| `uploads/road4.mp4` | 2,228,447 | `e985a48a66708f629b53635dac4a7c159573e1bb221dbbc5d264f28ccc41d263` |
| `weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.onnx` | 37,851,458 | `c41ae5b0bd1803bc0b896c7748a5e481f029381bbacb1c6563e1bf` |
| `weights/emergency/best.onnx` | 37,833,798 | `d98e94d34030c944f461f339052e5fd04d3a9a267778fc065e6b8986ffc65663` |

*(Full hashes also recorded in [STEP7_ENVIRONMENT_MANIFEST.json](file:///d:/uhv%20model/audit/emergency_optimization/STEP7_ENVIRONMENT_MANIFEST.json).)*

---

## 5. Ground-Truth Definition

- **Road 4 (`uploads/road4.mp4`):** `480x864`, `60.0 FPS`, `606` frames (`10.10s`). Verified with `DualInferenceDetector` (`best.onnx`, `max_dim=416`): ambulance (`category_id=100`) first appears at **frame 440 (`7.333s`, score `0.733`)** and last appears at **frame 578 (`9.633s`)**, `71` visible frames.
- **Roads 1–3 Audit:**
  - `uploads/road1.mp4` (`640x360`, `25.0 FPS`, `383` frames, `15.32s`): `1` isolated raw Emergency-V1 hit at frame `150` (`score=0.618`, `cat=102`) when sampled at step `15`.
  - `uploads/road2.mp4` (`3840x2160`, `50.0 FPS`, `2208` frames, `44.16s`): `2` raw Emergency-V1 hits at frames `1785` (`0.856`, `cat=101`) and `1800` (`0.823`, `cat=101`).
  - `uploads/road3.mp4` (`360x640`, `29.94 FPS`, `462` frames, `15.43s`): `0` raw emergency hits.

---

## 6. Benchmark Methodology

Each trial ran in a fresh Python subprocess with cold-start `VideoPipeline`, `DualInferenceDetector`, `EmergencyTracker`, `DecisionStore`, `SignalStateMachine`, `control_loop` (`20 Hz`), an ephemeral `uvicorn` server, and an `httpx` `/api/stream` SSE client. All timestamps used `time.monotonic_ns()` via behavior-preserving wrappers (see [STEP7_INSTRUMENTATION_NOTES.md](file:///d:/uhv%20model/audit/emergency_optimization/STEP7_INSTRUMENTATION_NOTES.md)).

---

## 7. 10-Run Control (`6e63d08`, Flags OFF) Results

- **Confirmed:** `4/10` (`3` Loop-1, `1` Loop-6 at `52,646.8 ms`) | **Timeouts (`>62s`):** `6/10` (`60.0%`)
- `T0 -> T2` (`n=4`): min `1,649.8 ms`, mean `14,418.1 ms`, median `1,688.0 ms`, P95 `45,007.3 ms`, max `52,646.8 ms`, std `25,485.8 ms`.
- `T3 -> T4` (`n=4`): min `15.34 ms`, mean `43.64 ms`, median `43.86 ms`, P95 `71.20 ms`, max `71.51 ms`, std `31.01 ms`.

---

## 8. 10-Run Optimized (`6e63d08`, Flags ON) Results

- **Confirmed:** `10/10` (**`10/10` Loop-1 = `100.0%`**) | **Timeouts:** `0/10`
- `T0 -> T2` (`n=10`): min `655.3 ms`, mean `1,061.5 ms`, median `935.5 ms`, P95 `1,571.3 ms`, max `1,614.7 ms`, std `366.0 ms`.
- `T0 -> T4` (`n=10`): min `656.9 ms`, mean `1,065.1 ms`, median `939.6 ms`, P95 `1,575.7 ms`, max `1,619.2 ms`, std `366.9 ms`.
- `T3 -> T4` (`n=10`): min `1.41 ms`, mean `3.10 ms`, median `2.68 ms`, P95 `4.97 ms`, max `5.19 ms`, std `1.26 ms`.

---

## 9. Side-by-Side Comparison Table

| Metric | Control (`6e63d08` Flags OFF) | Optimized (`6e63d08` Flags ON) | Improvement % | Step 3 Pre-Opt Baseline |
|---|---:|---:|---:|---:|
| **Loop-1 Confirmation Rate** | 30.0% (`3/10`) | **100.0% (`10/10`)** | **+70.0 pp** | 0.0% (`0/10`) |
| **Overall Confirmation (62s)** | 40.0% (`4/10`) | **100.0% (`10/10`)** | **+60.0 pp** | 20.0% (`2/10` in >22s) |
| **`T0 -> T0A` Mean / Median** | 1,199.1 / 1,293.5 ms (`n=10`) | **773.3 / 703.8 ms (`n=10`)** | **35.5% / 45.6%** | — |
| **`T0 -> T1` Mean / Median** | 1,199.1 / 1,293.5 ms (`n=10`) | **773.3 / 703.8 ms (`n=10`)** | **35.5% / 45.6%** | — |
| **`T0 -> T2` Mean / Median** | 14,418.1 / 1,688.0 ms (`n=4`) | **1,061.5 / 935.5 ms (`n=10`)** | **92.6% / 44.6%** | 19,640 ms (`n=2`) |
| **`T0 -> T3` Mean / Median** | 14,419.2 / 1,689.3 ms (`n=4`) | **1,062.0 / 935.9 ms (`n=10`)** | **92.6% / 44.6%** | — |
| **`T2 -> T3` Mean / Median** | 1.10 / 0.92 ms (`n=4`) | **0.51 / 0.34 ms (`n=10`)** | **53.4% / 63.0%** | — |
| **`T0 -> T4` Mean / Median** | 14,462.9 / 1,755.1 ms (`n=4`) | **1,065.1 / 939.6 ms (`n=10`)** | **92.6% / 46.5%** | — |
| **`T3 -> T4` Mean / Median** | 43.64 / 43.86 ms (`n=4`) | **3.10 / 2.68 ms (`n=10`)** | **92.9% / 93.9%** | — |
| **`T0 -> T5_YELLOW` Mean / Median** | 18,685.6 / 1,755.1 ms (`n=3`) | **8,807.4 / 1,476.3 ms (`n=8`)** | **52.9% / 15.9%** | — |

---

## 10. Per-Run Breakdown (Runs 1–10)

| Trial ID | Status | Loop 1? | Epoch | `T0->T0A` (ms) | `T0->T2` (ms) | `T0->T4` (ms) | `T3->T4` (ms) | `T0->T5_Y` (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `control_off_01` | `TIMEOUT_NO_CONFIRMATION` | False | — | 700.6 | `null` | `null` | `null` | `null` |
| `optimized_on_01` | `CONFIRMED` | **True** | 1 | 546.1 | 655.3 | 656.9 | 1.41 | `null`* |
| `control_off_02` | `CONFIRMED` | True | 1 | 932.2 | 1,649.8 | 1,722.2 | 71.51 | 1,652.2 |
| `optimized_on_02` | `CONFIRMED` | **True** | 1 | 599.2 | 753.6 | 756.2 | 2.15 | `null`* |
| `control_off_03` | `CONFIRMED` | True | 1 | 1,293.0 | 1,717.0 | 1,788.0 | 69.41 | 1,755.1 |
| `optimized_on_03` | `CONFIRMED` | **True** | 1 | 699.4 | 825.0 | 827.7 | 2.05 | 857.2 |
| `control_off_04` | `TIMEOUT_NO_CONFIRMATION` | False | — | 1,294.1 | `null` | `null` | `null` | `null` |
| `optimized_on_04` | `CONFIRMED` | **True** | 1 | 976.7 | 1,278.2 | 1,284.6 | 4.69 | 1,282.7 |
| `control_off_05` | `CONFIRMED` | True | 1 | 1,452.9 | 1,659.0 | 1,678.2 | 18.31 | `null`* |
| `optimized_on_05` | `CONFIRMED` | **True** | 1 | 834.0 | 1,045.9 | 1,051.4 | 5.19 | 41,243.6 |
| `control_off_06` | `TIMEOUT_NO_CONFIRMATION` | False | — | 1,528.2 | `null` | `null` | `null` | `null` |
| `optimized_on_06` | `CONFIRMED` | **True** | 1 | 714.9 | 1,425.0 | 1,427.7 | 2.47 | 1,431.7 |
| `control_off_07` | `TIMEOUT_NO_CONFIRMATION` | False | — | 824.5 | `null` | `null` | `null` | `null` |
| `optimized_on_07` | `CONFIRMED` | **True** | 1 | 620.0 | 725.3 | 728.5 | 2.89 | 21,702.5 |
| `control_off_08` | `CONFIRMED` | False | 6 | 1,573.7 | 52,646.8 | 52,663.0 | 15.34 | 52,649.5 |
| `optimized_on_08` | `CONFIRMED` | **True** | 1 | 1,001.7 | 1,614.7 | 1,619.2 | 4.33 | 1,620.1 |
| `control_off_09` | `TIMEOUT_NO_CONFIRMATION` | False | — | 1,511.2 | `null` | `null` | `null` | `null` |
| `optimized_on_09` | `CONFIRMED` | **True** | 1 | 1,052.6 | 1,518.3 | 1,522.4 | 3.44 | 1,520.9 |
| `control_off_10` | `TIMEOUT_NO_CONFIRMATION` | False | — | 880.6 | `null` | `null` | `null` | `null` |
| `optimized_on_10` | `CONFIRMED` | **True** | 1 | 688.1 | 773.3 | 776.1 | 2.38 | 800.4 |

*\*See Section 17 for explanation of `null` `T0->T5_Y` in `optimized_on_01`, `optimized_on_02`, and `control_off_05`.*

---

## 11. Loop-1 Confirmation Rates

| Outcome Category | `control_off` | `optimized_on` | Step 3 Pre-Opt Baseline |
|---|---:|---:|---:|
| First-pass Loop-1 confirmation | **3/10 (30.0%)** | **10/10 (100.0%)** | 0/10 (0.0%) |
| Post-rewind multi-loop confirmation | 1/10 (10.0%, Loop 6) | 0/10 (0.0%) | 2/10 (20.0%, Loops 2–3) |
| Observation-horizon timeout (`>62s`) | 6/10 (60.0%) | 0/10 (0.0%) | 8/10 pruned `>22s` |

---

## 12. Detection Reliability & False Positive Audit (All 20 Trials)

Totals summed across 10 trials per configuration (`~620s` per group):

| Road | `control_off` Raw (`>=0.15`) | `control_off` Confirmed (`APPROACHING`) | `optimized_on` Raw (`>=0.15`) | `optimized_on` Confirmed (`APPROACHING`) |
|---|---:|---:|---:|---:|
| **Road 1** | 72 | 1 | 82 | 2 |
| **Road 2** | 12 | 0 | 19 | 0 |
| **Road 3** | 0 | 0 | 0 | 0 |
| **Road 4 (GT)** | 135 | 5 | 337 | 59 |

- **Road 2 & Road 3:** `0` false confirmations, `0` false publications, `0` false preemptions across all 20 trials.
- **Road 1:** Real-world `best.onnx` produces occasional raw false-positive hits on `road1.mp4` (`72` in control, `82` in optimized across `~620s`), which resulted in `1` (`control_off_05`) and `2` (`optimized_on_01`, `optimized_on_02`) `APPROACHING` confirmations, but **`0` false preemptions** (`false_preemptions_r1_3_sum = 0`).

---

## 13. Scheduler Fairness, Cadence & Starvation Performance

| Metric | `control_off` (10-trial mean) | `optimized_on` (10-trial mean) |
|---|---:|---:|
| Total Emergency-V1 turns (sum) | 4,387 | **6,505** |
| Total Traffic YOLOv11-S turns (sum) | 4,387 | **2,520** |
| Emergency : Traffic invocation ratio | 1.000 | **2.589** |
| Mean per-turn inference duration | 139.87 ms | **94.08 ms** |
| Mean 4-road cycle time | 559.49 ms | **376.32 ms** |
| Roads 1–3 service interval (mean / P95 / max) | 0.572s / 0.730s / 0.897s | **0.497s / 0.785s / 1.156s** |
| Roads 1–3 elig-to-start (mean / P95 / max) | 0.572s / 0.785s / 0.897s | **0.497s / 0.785s / 1.156s** |
| Roads 1–3 elig-to-completion (mean / P95 / max) | 0.713s / 0.888s / 1.031s | **0.497s / 0.886s / 1.258s** |
| Tier 2 (`0.80s`) / Tier 0 (`1.20s`) triggers (sum) | 0 / 0 (legacy scheduler) | 538 / 14 |
| Road 4 candidate burst activations / turns (sum) | 0 / 0 | 122 / 452 |

*Note on `1.20s` Tier 0 ceiling:* `1.20s` is the **scheduler decision trigger threshold** (measured max `elig_to_start = 1.156s` mean, `1.260s` single-trial max). Because inference is non-preemptive, `elig_to_comp` adds one active inference turn (`~94–140 ms`), explaining `elig_to_comp` max `1.258s` mean / `1.413s` max.

---

## 14. CPU & Memory Resource Comparison

Measured with `psutil.Process` at `0.5s` intervals across 12 logical cores (`raw / 12 = normalized`):

| Resource | `control_off` | `optimized_on` |
|---|---:|---:|
| Normalized CPU Avg / Peak | 80.28% / 91.55% | **73.79% / 90.49%** |
| Raw Multi-Core CPU Avg / Peak | 963.4% / 1,098.6% | **885.5% / 1,085.9%** |
| RSS Memory Avg / Peak | 1,091.4 MB / 1,151.0 MB | **1,089.2 MB / 1,144.3 MB** |

`optimized_on` uses **~6.5 percentage points less average CPU** (`73.8%` vs. `80.3%`) because `skip_traffic=True` eliminates redundant YOLOv11-S passes while sustaining **48% more Emergency-V1 evaluations** (`6,505` vs. `4,387`).

---

## 15. Signal Safety Audit (All 20 Trials)

- Conflicting greens: **0**
- Direct `GREEN -> GREEN` transitions: **0**
- False preemptions on Roads 1–3: **0**
- Minimum `YELLOW` duration: `3.001s` (`control_off`), `3.000s` (`optimized_on`) — **all `>= 3.0s`**
- Minimum `ALL-RED` duration: `2.001s` (`control_off`), `2.004s` (`optimized_on`) — **all `>= 2.0s`**

---

## 16. Statistical Methodology

- Percentiles use linear interpolation (R-7 / NumPy default) over valid non-null trial values.
- `Improvement % = ((Control - Optimized) / Control) * 100`.
- Sample size limitation: `n = 10` per group; `control_off` had `n = 4` confirmed trials (`6/10` timed out at `>62s`), making `control_off` mean latency conservative (excludes 6 censored `>62s` runs).

---

## 17. Limitations & Observed Anomalies

1. **Git baseline availability:** `4a22412` did not track application code; direct live comparison is `6e63d08 (Flags OFF)` vs. `6e63d08 (Flags ON)`, supplemented by Step 3's pre-optimization baseline (`0/10` Loop-1).
2. **`T0 -> T5_YELLOW` `null` / delayed preemption in 3 trials:** In `optimized_on_01`, `optimized_on_02`, and `control_off_05`, Road 1 confirmed an `APPROACHING` event before/concurrent with Road 4, or `SignalStateMachine` was in a non-preemptable transition window; `0` false preemptions occurred.
3. **Road 1 raw false positives:** `best.onnx` emits sporadic detections on `road1.mp4` (`~0.13` per second), producing `3` total `APPROACHING` events across 20 × 62s runs (`1` control, `2` optimized).

---

## 18. Final Performance Conclusion

The Step 5 + Step 6A + Step 6B + pre-Step 7 architecture (`6e63d08`, Flags ON) **eliminates the 30–50s emergency detection and alert delay**, achieving **100% (`10/10`) Loop-1 confirmation** (`935.5 ms` median, `1,065.1 ms` median-to-SSE `939.6 ms`), **`3.10 ms` mean SSE push latency**, **lower average CPU (`73.8%` vs `80.3%`)**, and **100% signal safety compliance**.

---

## 19. Production-Readiness Sign-Off Notes

- Regression suite on `feature/step7-benchmark` (`6e63d08`): **`369 passed, 0 failed`** (`python -m pytest tests -q`, exit code `0`).
- Zero production source files modified during Step 7.
- All temporary benchmark directories (`_bench_control/`, `_bench_optimized/`, `_bench_tmp/`) removed cleanly.
- **STOP CONDITION RESPECTED:** Step 8 has **not** been started.
