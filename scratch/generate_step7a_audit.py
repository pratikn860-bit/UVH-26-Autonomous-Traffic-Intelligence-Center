"""
scratch/generate_step7a_audit.py
================================
Generates all Step 7A machine-readable evidence JSON files in
audit/emergency_optimization/:
  - STEP7A_ROAD1_GROUND_TRUTH_RESULTS.json
  - STEP7A_MISSING_YELLOW_RESULTS.json
  - STEP7A_TIMESTAMP_AUDIT_RESULTS.json
  - STEP7A_RECALCULATED_SUMMARY.json
"""
from __future__ import annotations

import json
import os
import statistics
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(REPO_ROOT, "audit", "emergency_optimization")
RAW_PATH = os.path.join(OUT_DIR, "STEP7_BENCHMARK_RAW_RUNS.json")
SUM_PATH = os.path.join(OUT_DIR, "STEP7_BENCHMARK_SUMMARY.json")


def pct_r7(vals: List[float], p: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return round(s[f], 3)
    return round(s[f] + (s[c] - s[f]) * (k - f), 3)


def stats(vals: List[Optional[float]]) -> Dict[str, Any]:
    v = [x for x in vals if x is not None]
    if not v:
        return {"n": 0, "min": None, "mean": None, "median": None, "p95": None, "max": None, "std": None}
    return {
        "n": len(v),
        "min": round(min(v), 3),
        "mean": round(statistics.mean(v), 3),
        "median": round(statistics.median(v), 3),
        "p95": pct_r7(v, 95),
        "max": round(max(v), 3),
        "std": round(statistics.stdev(v), 3) if len(v) >= 2 else 0.0,
    }


def main() -> int:
    raw = json.load(open(RAW_PATH))
    orig_sum = json.load(open(SUM_PATH))
    trials = raw["trials"]
    ctrl = [t for t in trials if t["config"] == "control_off"]
    opt = [t for t in trials if t["config"] == "optimized_on"]

    # 1. STEP7A_ROAD1_GROUND_TRUTH_RESULTS.json
    r1_events = []
    for t in trials:
        r1c = t["detection_audit"]["confirmed_events_by_road"]["1"]
        if r1c > 0:
            r1_events.append({
                "trial_id": t["trial_id"],
                "config": t["config"],
                "road_id": 1,
                "confirmed_approaching_count": r1c,
                "published_count": t["detection_audit"]["published_events_by_road"]["1"],
                "raw_detections_count": t["detection_audit"]["raw_emg_detections_by_road"]["1"],
                "false_preemptions_r1_3": t["safety_audit"]["false_preemptions_r1_3"],
                "classification": "FALSE_POSITIVE",
                "evidence": (
                    "Full 383-frame scan of uploads/road1.mp4 with DualInferenceDetector (best.onnx) "
                    "and visual inspection of frames 141 and 213 confirm zero emergency vehicles on Road 1. "
                    "best.onnx emits a full-frame (~99.5% area) cat=102 (Police Vehicle) false-positive bbox "
                    "[1.5, 0.0, 638.0, 360.0] across frames 138-150 (0.603-0.730), 205-218 (0.603-0.634), "
                    "and 298-307 (0.601-0.615)."
                ),
            })

    road1_gt = {
        "audit": "Part A - Road 1 APPROACHING Confirmation Audit",
        "overall_status": "GROUND_TRUTH_VERIFIED_FALSE_POSITIVES_IDENTIFIED",
        "road1_video_scan": {
            "path": "uploads/road1.mp4",
            "total_frames": 383,
            "fps": 25.0,
            "resolution": "640x360",
            "frames_with_best_onnx_ge_0_60": 23,
            "frame_clusters": ["138..150 (12 frames, max 0.730)", "205..218 (7 frames, max 0.634)", "298..307 (4 frames, max 0.615)"],
            "category_id": 102,
            "typical_bbox": [1.5, 0.0, 638.0, 360.0],
            "bbox_area_pct_of_frame": 99.5,
            "visual_inspection_frames": ["scratch/road1_frame141.jpg", "scratch/road1_frame213.jpg"],
            "ground_truth_emergency_vehicles_present": False,
        },
        "roads_2_and_3_verification": {
            "road2": "2 raw hits at frames 1785/1800 (cat=101); 0 confirmed events across all 20 Step 7 trials.",
            "road3": "0 raw hits and 0 confirmed events across all 20 Step 7 trials.",
        },
        "unexpected_events": r1_events,
    }
    json.dump(road1_gt, open(os.path.join(OUT_DIR, "STEP7A_ROAD1_GROUND_TRUTH_RESULTS.json"), "w"), indent=2)

    # 2. STEP7A_MISSING_YELLOW_RESULTS.json
    missing_yellow = {
        "audit": "Part B - Missing Road 4 YELLOW Transitions (optimized_on_01, optimized_on_02)",
        "overall_status": "PREEMPTION_COMPLETED_WITH_SIGNAL_INSTRUMENTATION_MISSING",
        "trials": [],
        "lifecycle_reproduction_evidence": {
            "script": "scratch/trace_part_b.py",
            "observed_sequence": [
                "0.00s: FSM_TRANS GREEN -> YELLOW (initial normal cycle to Road 2)",
                "3.01s: FSM_TRANS YELLOW -> ALL_RED_CLEARANCE (next=2)",
                "5.06s: FSM_TRANS ALL_RED_CLEARANCE -> GREEN (active=2)",
                "6.10s: TRK R1 APPROACHING (cat=102 false positive) -> FSM_TRANS GREEN -> YELLOW (next=1)",
                "8.08s: TRK R4 APPROACHING (cat=100 ambulance) -> FSM_REQ(road=4, EMERGENCY_PREEMPTION) -> True (cur=YELLOW, next updated 1->4 in-place!)",
                "9.16s: FSM_TRANS YELLOW -> ALL_RED_CLEARANCE (next=4)",
                "11.19s: FSM_TRANS ALL_RED_CLEARANCE -> GREEN (active=4) — Road 4 received emergency GREEN!",
            ],
            "root_cause": (
                "In both optimized_on_01 and optimized_on_02 (and control_off_05), Road 1 confirmed an APPROACHING "
                "false positive shortly before Road 4 confirmed, putting SignalStateMachine into YELLOW (next=1). "
                "When Road 4 confirmed ~2s later, request_transition(4, EMERGENCY_PREEMPTION) updated _next_road=4 "
                "in-place while fsm.state remained YELLOW. Because step7_trial_worker.py only checked `if fsm.state != prev_state:`, "
                "it missed the in-place _next_road=4 retargeting and recorded T5_YELLOW_ns=None even though Road 4 "
                "completed YELLOW -> ALL_RED_CLEARANCE -> GREEN."
            ),
        },
    }
    for tid in ("optimized_on_01", "optimized_on_02"):
        t = next(x for x in trials if x["trial_id"] == tid)
        missing_yellow["trials"].append({
            "trial_id": tid,
            "classification": "PREEMPTION_COMPLETED",
            "instrumentation_classification": "SIGNAL_INSTRUMENTATION_MISSING",
            "r1_confirmed": t["detection_audit"]["confirmed_events_by_road"]["1"],
            "t0_to_t2_ms": t["latencies_ms"]["T0_to_T2"],
            "t0_to_t4_ms": t["latencies_ms"]["T0_to_T4"],
            "recorded_t5_yellow_ms": t["latencies_ms"]["T0_to_T5_YELLOW"],
            "transitions_count": t["safety_audit"]["transitions_count"],
            "min_yellow_s": t["safety_audit"]["min_yellow_s"],
            "min_all_red_s": t["safety_audit"]["min_all_red_s"],
        })
    json.dump(missing_yellow, open(os.path.join(OUT_DIR, "STEP7A_MISSING_YELLOW_RESULTS.json"), "w"), indent=2)

    # 3. STEP7A_TIMESTAMP_AUDIT_RESULTS.json
    ts_trials = []
    for t in trials:
        m = t["milestones"]
        ts_trials.append({
            "trial_id": t["trial_id"],
            "config": t["config"],
            "T0A_ns": m["T0A_ns"],
            "T1_ns": m["T1_ns"],
            "identical": m["T0A_ns"] == m["T1_ns"],
            "T0A_frame": (m["T0A_meta"] or {}).get("frame"),
            "T1_frame": (m["T1_meta"] or {}).get("frame"),
            "T0A_conf": (m["T0A_meta"] or {}).get("confidence"),
            "T1_conf": (m["T1_meta"] or {}).get("confidence"),
            "classification": "INSTRUMENTATION_DEFECT",
        })
    ts_audit = {
        "audit": "Part C - T0A and T1 Instrumentation Audit",
        "overall_classification": "INSTRUMENTATION_DEFECT",
        "root_cause": (
            "detection/dual.py (_detect_direct_ort line 388) filters emergency detections at "
            "self.emergency_conf (0.60 from configs/models.yaml) before returning from detector.detect(). "
            "step7_trial_worker.py wrapped detector.detect() rather than _decode_ort_output(), so sub-threshold "
            "candidates (0.15 <= score < 0.60) were never visible to the wrapper, causing T0A to trigger on the "
            "exact same >=0.60 detection as T1 in all 20 trials."
        ),
        "raw_model_evidence_road4": {
            "frames_436_to_439_scores": [0.383, 0.399, 0.537, 0.567],
            "frame_440_score": 0.733,
            "proves_subthreshold_candidates_exist_before_frame_440": True,
        },
        "historical_reconstruction_possible": False,
        "historical_reconstruction_note": "Raw 0.15..0.60 detections were not persisted during the 20 original trials; T0A cannot be reconstructed without rerunning.",
        "trials": ts_trials,
    }
    json.dump(ts_audit, open(os.path.join(OUT_DIR, "STEP7A_TIMESTAMP_AUDIT_RESULTS.json"), "w"), indent=2)

    # 4. STEP7A_RECALCULATED_SUMMARY.json
    lat_keys = ["T0_to_T0A", "T0_to_T1", "T0_to_T2", "T0_to_T3", "T2_to_T3", "T0_to_T4", "T2_to_T4", "T3_to_T4", "T0_to_T5_YELLOW"]
    recalc_ctrl = {k: stats([t["latencies_ms"].get(k) for t in ctrl]) for k in lat_keys}
    recalc_opt = {k: stats([t["latencies_ms"].get(k) for t in opt]) for k in lat_keys}

    mismatches = []
    for grp_name, rec, orig in [
        ("control_off", recalc_ctrl, orig_sum["control_off_6e63d08"]["latencies_ms"]),
        ("optimized_on", recalc_opt, orig_sum["optimized_on_6e63d08"]["latencies_ms"]),
    ]:
        for k in lat_keys:
            if rec[k] != orig[k]:
                mismatches.append((grp_name, k, rec[k], orig[k]))

    recalc = {
        "audit": "Part D - Independent Recalculation of Step 7 Summary Statistics",
        "matches_original_step7_summary_exactly": len(mismatches) == 0,
        "mismatches": mismatches,
        "control_off": {
            "total_trials": len(ctrl),
            "loop1_confirmed": sum(1 for t in ctrl if t["loop1_confirmed"]),
            "overall_confirmed": sum(1 for t in ctrl if t["status"] == "CONFIRMED"),
            "timeouts": sum(1 for t in ctrl if t["status"] == "TIMEOUT_NO_CONFIRMATION"),
            "latencies_ms": recalc_ctrl,
        },
        "optimized_on": {
            "total_trials": len(opt),
            "loop1_confirmed": sum(1 for t in opt if t["loop1_confirmed"]),
            "overall_confirmed": sum(1 for t in opt if t["status"] == "CONFIRMED"),
            "timeouts": sum(1 for t in opt if t["status"] == "TIMEOUT_NO_CONFIRMATION"),
            "latencies_ms": recalc_opt,
        },
        "caveats": [
            "T0_to_T0A in original Step 7 reflects >=0.60 return boundary of detector.detect(), not raw >=0.15 decode.",
            "T0_to_T5_YELLOW n=8 in optimized_on (2 trials had in-place YELLOW retargeting missed by state!=prev_state hook).",
        ],
    }
    json.dump(recalc, open(os.path.join(OUT_DIR, "STEP7A_RECALCULATED_SUMMARY.json"), "w"), indent=2)
    print("Generated 4 Step 7A JSONs. Recalculation matches original summary:", len(mismatches) == 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
