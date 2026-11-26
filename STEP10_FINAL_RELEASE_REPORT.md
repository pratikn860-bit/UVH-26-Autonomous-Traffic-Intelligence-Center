# STEP 10 FINAL RELEASE REPORT

**Branch:** `feature/step10-complete-working-project` (based on `main` @ `9633bff`)  
**Release Gate Decision:** **HOLD MERGE & HOLD `v1.1.0` TAG** (per Section 25: *"If any acceptance requirement fails, do not merge or tag the release."*)  

---

## 1. Executive Summary
Step 10 implemented `MAX_EMERGENCY_BOX_AREA_RATIO = 0.85` (`detection/dual.py`), created `tests/test_step10_fullframe_guard.py`, authored a complete top-level `README.md`, and executed full Road 1/4 ONNX validation, 5-trial parity testing, live E2E verification, and full regression (`377/377` passed). While the `0.85` guard eliminated **100%** of Road 1's full-frame (`0.9957..0.9972`) false positives (`0` false confirmations/preemptions across all runs), empirical testing revealed that **`0.85` also rejects `34` genuine close-up Road 4 ambulance frames (`470..524`, `area_ratio = 0.8529..0.9823`)**, degrading live Loop-1 Road 4 confirmation from `5/5` (`9633bff`) to `0/5` (`DEGRADATION_OBSERVED`). Per Section 25, `main` (`9633bff`) and `v1.0.1-uvh26-prototype` are left untouched and `v1.1.0` is **not** tagged.

## 2. Empirical Acceptance Summary
- **Geometric guard & boundary tests (`8/8`):** `PASS`
- **Full regression suite (`377` collected, `377` passed, `0` failed) & asset hashes:** `PASS`
- **Road 1 full-frame hallucinations rejected (`375/375`, `0` false confirmations/preemptions):** `PASS`
- **Road 4 genuine ambulance preservation (`34/71` qualifying frames rejected at `0.85`):** `PARTIAL` / **`FAIL`**
- **5-trial latency parity (`0/5` Loop-1 vs `5/5` pre-guard):** **`FAIL` (`DEGRADATION_OBSERVED`)**
- **Live E2E preemption & recovery:** **`PARTIAL`** (4 roads active, `/api/state` & `/api/stream` connected, `0` safety violations, clean shutdown; Road 4 preemption `TIMEOUT`)
- **Merge & `v1.1.0` tag:** **`HOLD` (`NOT_MERGED` / `NOT_TAGGED` per Section 25)**

## 3. Recommended Next Step
Approve adjusting `MAX_EMERGENCY_BOX_AREA_RATIO` from `0.85` to **`0.99` (or `0.985`)**, which lies cleanly in the measured gap between Road 4's maximum genuine ambulance area (`0.9823`) and Road 1's minimum `>=0.60` full-frame hallucination (`0.9957`), then rerun Part C–H and tag `v1.1.0-uvh26-prototype`.
