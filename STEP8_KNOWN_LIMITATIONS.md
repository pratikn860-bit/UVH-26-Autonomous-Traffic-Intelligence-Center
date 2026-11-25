# STEP 8 — KNOWN LIMITATIONS & PROTOTYPE SCOPE

**Branch:** `feature/step8-final-release-verification`  
**Date:** 2026-11-25  

---

## 1. Prerecorded-Video Prototype Scope (Non-Certified)
UVH-26 is a **software research/engineering prototype** evaluated exclusively on four prerecorded MP4 video streams (`uploads/road1.mp4`–`road4.mp4`) on CPU (`ONNX Runtime`). It is **not** certified, tested, or approved for direct physical control of real-world traffic signal hardware or NEMA/ATC controllers.

## 2. Emergency-V1 (`best.onnx`) Full-Frame False Positives on Road 1
- Full 383-frame scan and visual inspection of `uploads/road1.mp4` confirmed zero real emergency vehicles.
- `best.onnx` emitted `23` frames of a full-frame (`~99.5%` image area, `[1.5, 0.0, 638.0, 360.0]`) `category_id=102` (Police Vehicle) false positive (`0.601–0.730`), causing **3 false emergency confirmations** across 20 trials (`control_off_05`, `optimized_on_01`, `optimized_on_02`) and **2 false preemption requests / false `YELLOW` initiations** (`optimized_on_01`, `optimized_on_02`, retargeted in-place to Road 4 before `ALL-RED`; `0` false emergency `GREEN` grants).
- **Implication:** Zero false positives on arbitrary real-world video streams cannot be guaranteed without retraining `best.onnx` or adding a separate validated geometric/area filter in a future phase.

## 3. Step 7 Mode B Benchmark Limitations
- **Baseline availability:** Commit `4a22412` tracked only upstream dataset/README/weight metadata (no application source files). Step 7 therefore executed **Mode B** (`6e63d08 Flags OFF` vs. `6e63d08 Flags ON`) alongside the historical Step 3 pre-Step 5 reference (`0/10` Loop-1).
- **Sample size & censoring:** `n = 10` paired 62s trials per configuration; `control_off` had `6/10` timeouts (`>62s`), so `control_off` latency stats (`n = 4`) are conservative.

## 4. Historical `T0A` Hook Limitation (Step 7 Raw Data)
- `step7_trial_worker.py` wrapped `detector.detect()`, which filters at `self.emergency_conf = 0.60` internally (`detection/dual.py` line 388). Consequently, raw `0.15 <= score < 0.60` candidate detections were not captured in the 20 original trials (`T0A_ns == T1_ns`), and historical raw `T0A` cannot be reconstructed without rerunning.

## 5. In-Place `YELLOW` Retargeting Hook Limitation
- `step7_trial_worker.py` recorded `T5_YELLOW_ns` only on `fsm.state != prev_state`, missing `optimized_on_01` and `optimized_on_02` where `fsm.state` was already `YELLOW` (from Road 1's false `YELLOW` initiation) and `_next_road` was retargeted in-place to Road 4.

## 6. Non-Preemptive Inference Duration vs. Tier 0 Trigger
- `1.20s` Tier 0 is a **scheduler decision trigger threshold** (`elig-to-start` mean max `1.156s`, peak `1.260s`), not a post-inference completion guarantee (`elig-to-comp` max `1.413s` includes one active non-preemptive inference turn).
