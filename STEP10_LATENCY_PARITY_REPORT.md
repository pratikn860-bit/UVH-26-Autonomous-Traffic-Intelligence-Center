# STEP 10 LATENCY PARITY REPORT

**Pre-Guard Reference:** `9633bff` (isolated detached worktree)  
**Post-Guard Implementation:** `feature/step10-complete-working-project` (`MAX_EMERGENCY_BOX_AREA_RATIO = 0.85`)  
**Parity Classification:** **`DEGRADATION_OBSERVED`**  

---

## 1. Five-Trial Paired Comparison Results (`25.0s` Horizon, Flags ON)

| Metric | Pre-Guard (`9633bff`, `n=5`) | Post-Guard (`Step 10 0.85`, `n=5`) |
|---|---:|---:|
| **Loop-1 Confirmation Rate** | **5 / 5 (100%)** | **0 / 5 (0%)** |
| **Timeouts (`>25s`)** | **0 / 5** | **5 / 5** |
| **Road 1 False Confirmations / YELLOWs** | 2 confirmations / 2 YELLOWs | **0 confirmations / 0 YELLOWs** |
| **`T0 -> T1` (Mean / Median, `n=5`)** | 709.5 / 818.7 ms | 2,792.5 / 764.2 ms |
| **`T0 -> T2` (Mean / Median)** | 1,105.7 / 1,352.7 ms (`n=5`) | `null` (`n=0`) |
| **`T0 -> T4` (Mean / Median)** | 1,117.4 / 1,355.3 ms (`n=5`) | `null` (`n=0`) |
| **`T3 -> T4` (Mean / Median)** | 3.42 / 3.23 ms (`n=5`) | `null` (`n=0`) |
| **`T0 -> T5_YELLOW` (Mean / Median)** | 1,128.9 / 1,367.3 ms (`n=5`) | `null` (`n=0` emergency; `12,658.7 ms` in `post_03` was `NORMAL_PRIORITY` 15s cycle) |

*Notes: Negative `T0 -> T0A_RAW` in `pre_01`, `pre_03`, `post_01`, `post_03`, `post_05` reflects occasional `cat=102` sub-threshold hints decoded around frame `340..353` before Road 4 frame `440`. With `n=5`, statistical significance is not claimed; full per-trial data is in [STEP10_LATENCY_PARITY_RESULTS.json](file:///audit/emergency_optimization/STEP10_LATENCY_PARITY_RESULTS.json).*

## 2. Root Cause of Degradation

Because `road4.mp4` (`480x864`) has genuine close-up ambulance frames `470..484` and `504..524` filling `85.29%–98.23%` of the frame, `MAX_EMERGENCY_BOX_AREA_RATIO = 0.85` rejects those `34` qualifying frames, preventing `EmergencyTracker` from collecting `3-of-5` IoU-consistent hits under live 4-road sampling (`~0.35s` inter-turn interval). Increasing the guard in a future approved change to **`0.985` or `0.99`** cleanly separates Road 4 (`<= 0.9823`) from Road 1 (`>= 0.9957`).
