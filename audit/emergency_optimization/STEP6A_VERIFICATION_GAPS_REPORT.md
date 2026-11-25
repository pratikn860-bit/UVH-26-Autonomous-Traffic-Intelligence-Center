# UVH-26 — STEP 6A VERIFICATION HARDENING REPORT
## Resolution of the Four Verification Weaknesses (Issues A, B, C, D)

**Date:** 2026-11-25  
**Follow-Up Branch:** `feature/step6a-verification-hardening`  
**Base Commit (Preserved):** `79229f4ebb3ba028a60ee306f07a5e2adf497fc3` (`feature/step5-emergency-latency-optimization`)  
**Scope:** Verification hardening only — zero production source code modifications, zero model weight changes, zero threshold changes (`0.60`), zero signal timing changes (`yellow=3.0s`, `all_red=2.0s`), zero changes to the 3-hit confirmation rule.

---

## 1. Git Baseline & Pre-Modification State

| Item | Value |
|---|---|
| **Pre-modification Branch** | `feature/step5-emergency-latency-optimization` |
| **Base Commit** | `79229f4` (`feat(UVH-26): implement Step 5 emergency detection architecture`) |
| **Follow-up Branch** | `feature/step6a-verification-hardening` |
| **Baseline Test Count** | `325` tests collected (`325 passed`, `0` failures) |
| **Post-hardening Test Count** | `343 passed in 24.89s` (`325` existing + `18` new tests in [`tests/test_step6a_verification_hardening.py`](file:///d:/uhv%20model/tests/test_step6a_verification_hardening.py)) |
| **Port 8000 / Docker** | Untouched (no active service disrupted) |

---

## 2. The Four Verification Weaknesses & How Each Was Corrected

| Issue | Previous Weakness | Correction Implemented |
|---|---|---|
| **A — Real Inference Cadence** | [`test_asymmetric_cadence_and_independent_road_counters`](file:///d:/uhv%20model/tests/test_step5_emergency_architecture.py#L118-L133) manually incremented `_road_turn_counts` in a loop instead of running `VideoPipeline._inference_loop()`. | Executed the **real** [`VideoPipeline._inference_loop()`](file:///d:/uhv%20model/control/video_pipeline.py#L668-L961) -> [`ProcessWorker.detect()`](file:///d:/uhv%20model/backend-api/process_worker.py#L112-L178) -> [`DualInferenceDetector.detect()`](file:///d:/uhv%20model/detection/dual.py#L325-L350) with `_RecordingModelSession` wrappers AND a real ONNX Runtime smoke test using `UVH-26-MV-YOLOv11-S.onnx` and `best.onnx`. |
| **B — Scheduler Service-Delay** | [`test_scheduler_hard_starvation_safeguard_scenarios`](file:///d:/uhv%20model/tests/test_step5_emergency_architecture.py#L269-L296) measured waiting time only at iteration start before inference ran. | Instrumented [`VideoPipeline._select_next_road()`](file:///d:/uhv%20model/control/video_pipeline.py#L513-L600) across 12 stress scenarios + a live multi-threaded `_inference_loop()` test, separating threshold, scheduler decision delay, eligibility-to-start, eligibility-to-completion, and inter-service interval (P50, P95, Max). |
| **C — DecisionStore TTL & Lifecycle** | Tested helper `_is_signal_preemption_dependent()` and `SignalStateMachine` separately without exercising `DecisionStore` TTL, `EmergencyTracker`, `EmergencyManager`, and `SignalStateMachine` together across all 12 lifecycle states. | Wired real `SimulationClock`, `DecisionStore`, `EmergencyTracker`, `ProcessWorker`, `EmergencyManager`, `SignalStateMachine`, and `VideoPipeline` TTL pruning across all 12 scenarios (`UNCONFIRMED`, `APPROACHING`, `CROSSED`, `CLEARED`, `YELLOW`, `ALL_RED_CLEARANCE`, emergency `GREEN`, video rewind, duplicate publication, normal recovery, and 60s `DecisionStore` staleness). |
| **D — Video EOF & Rewind Epoch** | [`test_reset_unconfirmed_preserves_confirmed_and_epoch_increments`](file:///d:/uhv%20model/tests/test_step5_emergency_architecture.py#L317-L347) manually executed `pipe.playback_epochs[4] += 1` and `pipe._on_video_loop(...)`. | Created deterministic AVI test videos with `cv2.VideoWriter`, started real [`VideoPipeline._decoder_loop()`](file:///d:/uhv%20model/control/video_pipeline.py#L345-L482) threads (`cv2.VideoCapture`), and verified real `EOF -> rewind -> epoch increment -> _on_video_loop -> reset_unconfirmed -> burst clear` without manual epoch increments. |

---

## 3. Production Source Code Status & Modified Files

- **Production source code changed?** **No** (`production_source_modified: false`). All four verification gaps were solved cleanly with integration tests exercising the real production paths.
- **Exact files added/modified on `feature/step6a-verification-hardening`:**
  - [`tests/test_step6a_verification_hardening.py`](file:///d:/uhv%20model/tests/test_step6a_verification_hardening.py) (18 new integration tests)
  - [`scratch/generate_step6a_evidence.py`](file:///d:/uhv%20model/scratch/generate_step6a_evidence.py) (evidence runner)
  - [`audit/emergency_optimization/STEP6A_VERIFICATION_GAPS_REPORT.md`](file:///d:/uhv%20model/audit/emergency_optimization/STEP6A_VERIFICATION_GAPS_REPORT.md)
  - [`audit/emergency_optimization/STEP6A_INFERENCE_CADENCE_RESULTS.json`](file:///d:/uhv%20model/audit/emergency_optimization/STEP6A_INFERENCE_CADENCE_RESULTS.json)
  - [`audit/emergency_optimization/STEP6A_SCHEDULER_TIMING_RESULTS.json`](file:///d:/uhv%20model/audit/emergency_optimization/STEP6A_SCHEDULER_TIMING_RESULTS.json)
  - [`audit/emergency_optimization/STEP6A_EVENT_TTL_RESULTS.json`](file:///d:/uhv%20model/audit/emergency_optimization/STEP6A_EVENT_TTL_RESULTS.json)
  - [`audit/emergency_optimization/STEP6A_VIDEO_EPOCH_RESULTS.json`](file:///d:/uhv%20model/audit/emergency_optimization/STEP6A_VIDEO_EPOCH_RESULTS.json)
  - [`audit/emergency_optimization/STEP6A_REGRESSION_RESULTS.json`](file:///d:/uhv%20model/audit/emergency_optimization/STEP6A_REGRESSION_RESULTS.json)

---

## 4. Issue A — Actual Model-Call Evidence

Executed via [`VideoPipeline._inference_loop()`](file:///d:/uhv%20model/control/video_pipeline.py#L668-L961) across 18 scheduled turns (Road 1: 6 turns; Roads 2, 3, 4: 4 turns each):
- **Emergency-V1 invocations:** `18 / 18` (`100%`, cadence `1`).
- **Traffic YOLO invocations:** `9 / 18` (`50%`, cadence `2`: Turn 1 `skip_traffic=True`, Turn 2 `skip_traffic=False`, etc.).
- **Zero fabricated traffic detections:** When `skip_traffic=True`, `detection_output_sources` contained no `"uvh26"` entries.
- **Road independence:** Road 1's 6 turns did not shift Roads 2, 3, or 4's Turn 1 `skip_traffic=True` / Turn 2 `skip_traffic=False` alignment.
- **Candidate burst override:** When Road 4 emitted an emergency detection on Turn 1, Turn 2 (an even turn) forced `skip_traffic=True`, executing Emergency-V1 only and confirming `APPROACHING` on Turn 3.
- **Real ONNX Weights Smoke Test:** Using `weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.onnx` and `weights/emergency/best.onnx` through `VideoPipeline._inference_loop()` over 4 turns (2 per road): `ort_emergency_calls = 4`, `ort_traffic_calls = 2` (`PASS`).

Full turn-by-turn log: [`STEP6A_INFERENCE_CADENCE_RESULTS.json`](file:///d:/uhv%20model/audit/emergency_optimization/STEP6A_INFERENCE_CADENCE_RESULTS.json).

---

## 5. Issue B — Actual Scheduler Timing Results (Including Inference Duration)

Thresholds: `hard_starvation_ceiling_sec = 1.20s`, `ordinary_starvation_threshold_sec = 0.80s`.  
Note: Because inference is **non-preemptive**, eligibility-to-start can exceed `1.20s` by up to one in-flight inference turn, and eligibility-to-completion includes the road's own inference duration. Therefore no hard deterministic sub-1.20s completion guarantee is claimed; all measured bounds are reported below from [`STEP6A_SCHEDULER_TIMING_RESULTS.json`](file:///d:/uhv%20model/audit/emergency_optimization/STEP6A_SCHEDULER_TIMING_RESULTS.json):

| Scenario | Decision Delay Max (ms) | Elig-to-Start P50 / P95 / Max (s) | Elig-to-Completion P50 / P95 / Max (s) | Inter-Service Max (s) |
|---|---|---|---|---|
| `1_four_normal_roads` | 0.0119 | 0.550 / 0.550 / 0.550 | 0.715 / 0.715 / 0.715 | 0.715 |
| `2_one_emergency_candidate` | 0.0139 | 0.550 / 0.809 / 1.095 | 0.715 / 0.974 / 1.260 | 1.260 |
| `3_two_simultaneous_candidates` | 0.0081 | 0.550 / 0.984 / 1.092 | 0.715 / 1.204 / 1.257 | 1.257 |
| `4_three_simultaneous_candidates` | 0.0084 | 0.495 / 0.550 / 0.984 | 0.715 / 0.715 / 1.204 | 1.204 |
| `5_all_roads_approaching_hard_deadlines` | 0.0460 | 0.610 / 0.610 / 0.610 | 0.775 / 0.775 / 0.775 | 0.775 |
| `6_continuous_candidate_activation` | 0.0088 | 0.165 / 1.039 / 1.039 | 0.274 / 1.204 / 1.204 | 1.204 |
| `7_variable_inference_durations` | 0.0073 | 0.650 / 0.750 / 0.850 | 0.800 / 0.950 / 1.000 | 1.000 |
| `8_4k_road2_workload` | 0.2644 | 0.172 / 1.060 / 1.060 | 0.398 / 1.232 / 1.232 | 1.232 |
| `9_empty_frame_buffers` | 0.0117 | 0.450 / 0.450 / 0.450 | 0.600 / 0.600 / 0.600 | 0.600 |
| `10_candidate_release_and_reactivation` | 0.0962 | 0.440 / 0.660 / 0.660 | 0.550 / 0.770 / 0.770 | 0.770 |
| `11_inference_exceptions_fast_fail` | 0.0269 | 0.150 / 1.120 / 1.270 | 0.335 / 1.270 / 1.420 | 1.280 |
| `12_delayed_frame_arrival` | 0.0158 | 0.450 / 0.520 / 0.520 | 0.670 / 0.670 / 0.670 | 0.890 |

Additionally, `test_issue_b_real_inference_loop_service_delay_with_exceptions` ran the real `VideoPipeline._inference_loop()` thread with an injected `RuntimeError` on Road 3; `ProcessWorker.detect()` caught it cleanly and all 4 roads continued to be served.

---

## 6. Issue C — Actual DecisionStore TTL & Signal Lifecycle Results

All 12 lifecycle scenarios passed in [`STEP6A_EVENT_TTL_RESULTS.json`](file:///d:/uhv%20model/audit/emergency_optimization/STEP6A_EVENT_TTL_RESULTS.json):
- `UNCONFIRMED` candidate expired silently after misses without entering `DecisionStore`.
- Confirmed `APPROACHING` published once to `DecisionStore._immediate_emergencies` and triggered `EMERGENCY_PREEMPTION`; duplicate `APPROACHING` frames did not duplicate publications.
- TTL expiry (`> 25.0s`) did **not** prune `_active_emergency_events[(4, track_id)]` during `YELLOW`, `ALL_RED_CLEARANCE`, or emergency `GREEN`, and `request_transition(2)` during `ALL_RED_CLEARANCE` was rejected (`False`).
- `CROSSED` -> `CLEARED` cleared `_active_emergency_events` and `DecisionStore._immediate_emergencies` and restored `NORMAL_PRIORITY`.
- Inactive stale event on Road 2 (`> 25.0s`, not preemption-dependent) was safely pruned, and `DecisionStore.get_latest(100.0)` reported `stale=True` after 60s TTL.

**Observed Design Coupling (Documented, Not Modified):** In [`SignalStateMachine._enter`](file:///d:/uhv%20model/control/signal_state_machine.py#L230-L241), `_emergency_preemption` is cleared when entering `YELLOW`, so when `ALL_RED_CLEARANCE -> GREEN` completes, `_current_phase_is_emergency` is initially `False` until [`control/main_loop.py`](file:///d:/uhv%20model/control/main_loop.py#L122-L126) invokes `request_transition(selected_road, now, reason="EMERGENCY_PREEMPTION")` on the next control tick (which sets `_current_phase_is_emergency = True`). Existing regression test `test_emergency_preemption_sequence` explicitly asserts this `SignalStateMachine` behavior, so it was preserved unmodified.

---

## 7. Issue D — Real Video EOF, Rewind & Epoch Management Results

Using real AVI files opened by `cv2.VideoCapture` inside [`VideoPipeline._decoder_loop()`](file:///d:/uhv%20model/control/video_pipeline.py#L345-L482) ([`STEP6A_VIDEO_EPOCH_RESULTS.json`](file:///d:/uhv%20model/audit/emergency_optimization/STEP6A_VIDEO_EPOCH_RESULTS.json)):
- Road 4 (5 frames @ 30 FPS) reached real `EOF -> rewind -> playback_epochs[4] == 3` while Road 1 (120 frames) stayed at `playback_epochs[1] == 1`.
- Unconfirmed 2-hit track on Road 4 was purged (`unconfirmed_purged: true`), candidate burst flag was cleared (`candidate_burst_cleared: true`), and 1 hit in Epoch 3 did not confirm (`cross_epoch_1hit_confirmed: false`).
- Confirmed `APPROACHING` event `(4, 10)` and active `SignalStateMachine` `YELLOW` preemption were preserved (`confirmed_event_preserved: true`, `fsm_state_preserved: "YELLOW"`).
- `start()` / `stop()` cycles cleanly reset `playback_epochs` to `{1: 1, 4: 1}` without corrupting state.

---

## 8. Regression Results & Remaining Limitations

- **Step 6A Hardening Suite:** `python -m pytest tests/test_step6a_verification_hardening.py -v` → **18 passed in 5.31s**.
- **Full Regression Suite:** `python -m pytest tests -q` → **343 passed in 24.89s** (`0` failed, `0` skipped, exit code `0`).
- **Remaining Limitations:** Full 10-run end-to-end before/after latency benchmarking on the 4 junction videos (`road1.mp4`–`road4.mp4`) is deferred to Step 7 per project instructions.
