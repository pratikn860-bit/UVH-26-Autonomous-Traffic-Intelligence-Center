"""
scratch/generate_step7_deliverables.py
======================================
Reads audit/emergency_optimization/STEP7_BENCHMARK_RAW_RUNS.json and writes:
  - audit/emergency_optimization/STEP7_BENCHMARK_SUMMARY.json
  - audit/emergency_optimization/STEP7_ENVIRONMENT_MANIFEST.json
  - audit/emergency_optimization/STEP7_GROUND_TRUTH_AND_RUN_MATRIX.json
Prints full statistical tables for STEP7_FINAL_BENCHMARK_REPORT.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from typing import Any, Dict, List, Optional

import cv2
import onnxruntime as ort
import psutil

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(REPO_ROOT, "audit", "emergency_optimization")
RAW_PATH = os.path.join(OUT_DIR, "STEP7_BENCHMARK_RAW_RUNS.json")


def percentile_linear(values: List[float], p: float) -> Optional[float]:
    """Linear-interpolation percentile (R-7 / NumPy default)."""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return round(s[f], 3)
    return round(s[f] + (s[c] - s[f]) * (k - f), 3)


def summarize(values: List[Optional[float]]) -> Dict[str, Any]:
    valid = [v for v in values if v is not None]
    n = len(valid)
    if n == 0:
        return {"n": 0, "min": None, "mean": None, "median": None, "p95": None, "max": None, "std": None}
    return {
        "n": n,
        "min": round(min(valid), 3),
        "mean": round(statistics.mean(valid), 3),
        "median": round(statistics.median(valid), 3),
        "p95": percentile_linear(valid, 95),
        "max": round(max(valid), 3),
        "std": round(statistics.stdev(valid), 3) if n >= 2 else 0.0,
    }


def improvement_pct(base_val: Optional[float], opt_val: Optional[float]) -> Optional[float]:
    if base_val is None or opt_val is None or base_val == 0:
        return None
    return round(((base_val - opt_val) / base_val) * 100.0, 2)


def sha256_file(rel_path: str) -> Dict[str, Any]:
    p = os.path.join(REPO_ROOT, rel_path)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return {"path": rel_path, "size_bytes": os.path.getsize(p), "sha256": h.hexdigest()}


def main() -> int:
    with open(RAW_PATH, "r") as f:
        raw = json.load(f)
    trials = raw["trials"]
    ctrl = [t for t in trials if t["config"] == "control_off"]
    opt = [t for t in trials if t["config"] == "optimized_on"]

    latency_keys = [
        "T0_to_T0A",
        "T0_to_T1",
        "T0_to_T2",
        "T0_confirm_epoch_to_T2",
        "T0_to_T3",
        "T2_to_T3",
        "T0_to_T4",
        "T2_to_T4",
        "T3_to_T4",
        "T0_to_T5_YELLOW",
    ]

    def agg_group(grp: List[Dict[str, Any]]) -> Dict[str, Any]:
        confirmed = [t for t in grp if t["status"] == "CONFIRMED"]
        loop1 = [t for t in grp if t["loop1_confirmed"]]
        post_loop1 = [t for t in confirmed if not t["loop1_confirmed"]]
        timeouts = [t for t in grp if t["status"] == "TIMEOUT_NO_CONFIRMATION"]
        infra_fail = [t for t in grp if t["status"] == "INFRA_FAILURE"]

        lat_stats = {
            k: summarize([t["latencies_ms"].get(k) for t in grp])
            for k in latency_keys
        }

        # Scheduler & fairness
        r13_si_means = [t["scheduler_fairness"]["roads_1_3_service_interval_s"]["mean"] for t in grp]
        r13_si_p95s = [t["scheduler_fairness"]["roads_1_3_service_interval_s"]["p95"] for t in grp]
        r13_si_maxs = [t["scheduler_fairness"]["roads_1_3_service_interval_s"]["max"] for t in grp]
        r13_es_means = [t["scheduler_fairness"]["roads_1_3_elig_to_start_s"]["mean"] for t in grp]
        r13_es_p95s = [t["scheduler_fairness"]["roads_1_3_elig_to_start_s"]["p95"] for t in grp]
        r13_es_maxs = [t["scheduler_fairness"]["roads_1_3_elig_to_start_s"]["max"] for t in grp]
        r13_ec_means = [t["scheduler_fairness"]["roads_1_3_elig_to_comp_s"]["mean"] for t in grp]
        r13_ec_p95s = [t["scheduler_fairness"]["roads_1_3_elig_to_comp_s"]["p95"] for t in grp]
        r13_ec_maxs = [t["scheduler_fairness"]["roads_1_3_elig_to_comp_s"]["max"] for t in grp]

        # Detection audit sums
        raw_by_r = {str(r): sum(t["detection_audit"]["raw_emg_detections_by_road"][str(r)] for t in grp) for r in (1, 2, 3, 4)}
        hints_by_r = {str(r): sum(t["detection_audit"]["candidate_hints_by_road"][str(r)] for t in grp) for r in (1, 2, 3, 4)}
        conf_by_r = {str(r): sum(t["detection_audit"]["confirmed_events_by_road"][str(r)] for t in grp) for r in (1, 2, 3, 4)}
        pub_by_r = {str(r): sum(t["detection_audit"]["published_events_by_road"][str(r)] for t in grp) for r in (1, 2, 3, 4)}

        # Safety audit
        min_yellow = min([t["safety_audit"]["min_yellow_s"] for t in grp if t["safety_audit"]["min_yellow_s"] is not None], default=None)
        min_all_red = min([t["safety_audit"]["min_all_red_s"] for t in grp if t["safety_audit"]["min_all_red_s"] is not None], default=None)

        return {
            "total_trials": len(grp),
            "confirmed_count": len(confirmed),
            "loop1_confirmed_count": len(loop1),
            "loop1_confirmation_rate_pct": round(100.0 * len(loop1) / len(grp), 1) if grp else 0.0,
            "post_loop1_confirmed_count": len(post_loop1),
            "timeout_count": len(timeouts),
            "infra_failure_count": len(infra_fail),
            "latencies_ms": lat_stats,
            "detection_audit_totals": {
                "raw_emg_detections_by_road": raw_by_r,
                "candidate_hints_by_road": hints_by_r,
                "confirmed_events_by_road": conf_by_r,
                "published_events_by_road": pub_by_r,
            },
            "scheduler_fairness": {
                "total_emg_turns_sum": sum(t["scheduler_fairness"]["total_emg_turns"] for t in grp),
                "total_traffic_turns_sum": sum(t["scheduler_fairness"]["total_traffic_turns"] for t in grp),
                "emg_to_traffic_ratio": summarize([t["scheduler_fairness"]["emg_to_traffic_ratio"] for t in grp]),
                "mean_inference_ms": summarize([t["scheduler_fairness"]["mean_inference_ms"] for t in grp]),
                "mean_4road_cycle_ms": summarize([t["scheduler_fairness"]["mean_4road_cycle_ms"] for t in grp]),
                "roads_1_3_service_interval_mean_s": summarize(r13_si_means),
                "roads_1_3_service_interval_p95_s": summarize(r13_si_p95s),
                "roads_1_3_service_interval_max_s": summarize(r13_si_maxs),
                "roads_1_3_elig_to_start_mean_s": summarize(r13_es_means),
                "roads_1_3_elig_to_start_p95_s": summarize(r13_es_p95s),
                "roads_1_3_elig_to_start_max_s": summarize(r13_es_maxs),
                "roads_1_3_elig_to_comp_mean_s": summarize(r13_ec_means),
                "roads_1_3_elig_to_comp_p95_s": summarize(r13_ec_p95s),
                "roads_1_3_elig_to_comp_max_s": summarize(r13_ec_maxs),
                "tier2_triggers_sum": sum(t["scheduler_fairness"]["tier2_triggers"] for t in grp),
                "tier0_triggers_sum": sum(t["scheduler_fairness"]["tier0_triggers"] for t in grp),
                "candidate_burst_activations_sum": sum(t["scheduler_fairness"]["candidate_burst_activations"] for t in grp),
                "candidate_burst_turns_sum": sum(t["scheduler_fairness"]["candidate_burst_turns"] for t in grp),
            },
            "resources": {
                "cpu_raw_avg_pct": summarize([t["resources"]["cpu_raw_avg_pct"] for t in grp]),
                "cpu_raw_peak_pct": summarize([t["resources"]["cpu_raw_peak_pct"] for t in grp]),
                "cpu_norm_avg_pct": summarize([t["resources"]["cpu_norm_avg_pct"] for t in grp]),
                "cpu_norm_peak_pct": summarize([t["resources"]["cpu_norm_peak_pct"] for t in grp]),
                "rss_avg_mb": summarize([t["resources"]["rss_avg_mb"] for t in grp]),
                "rss_peak_mb": summarize([t["resources"]["rss_peak_mb"] for t in grp]),
            },
            "safety_audit": {
                "direct_green_to_green_sum": sum(t["safety_audit"]["direct_green_to_green"] for t in grp),
                "conflicting_greens_sum": sum(t["safety_audit"]["conflicting_greens"] for t in grp),
                "false_preemptions_r1_3_sum": sum(t["safety_audit"]["false_preemptions_r1_3"] for t in grp),
                "min_yellow_s": min_yellow,
                "min_all_red_s": min_all_red,
            },
            "instrumentation_overhead_ms": summarize([t["instrumentation_overhead_ms"] for t in grp]),
        }

    ctrl_agg = agg_group(ctrl)
    opt_agg = agg_group(opt)

    improvements = {}
    for k in latency_keys:
        improvements[k] = {
            "mean_improvement_pct": improvement_pct(ctrl_agg["latencies_ms"][k]["mean"], opt_agg["latencies_ms"][k]["mean"]),
            "median_improvement_pct": improvement_pct(ctrl_agg["latencies_ms"][k]["median"], opt_agg["latencies_ms"][k]["median"]),
            "p95_improvement_pct": improvement_pct(ctrl_agg["latencies_ms"][k]["p95"], opt_agg["latencies_ms"][k]["p95"]),
        }

    summary = {
        "benchmark_mode": "Mode B: Controlled Feature-Flag Ablation on 6e63d08 + Step 3 Historical Pre-Optimization Baseline Reference",
        "percentile_methodology": "Linear interpolation (R-7 / NumPy default) over valid non-null trial values",
        "sample_size_note": "n=10 trials per configuration; control_off had 4/10 confirmed (3 Loop-1, 1 Loop-6) and 6/10 timeouts (>62s), so control_off latency stats reflect only n=4 confirmed trials.",
        "control_off_6e63d08": ctrl_agg,
        "optimized_on_6e63d08": opt_agg,
        "improvement_vs_control_off": improvements,
        "historical_pre_step5_baseline_step3": {
            "source": "audit/emergency_optimization/STEP3_ROOT_CAUSE_ANALYSIS.md",
            "total_trials": 10,
            "loop1_confirmed_count": 0,
            "loop1_confirmation_rate_pct": 0.0,
            "post_loop1_confirmed_count": 2,
            "post_loop1_confirm_times_sec": [19.08, 20.20],
            "mean_confirmed_alert_delay_sec": 19.64,
            "pruned_within_22s_count": 8,
            "mean_4road_cycle_ms": 522.10,
            "git_note": "Commit 4a22412 only tracked upstream dataset/weight metadata prior to Step 5; pre-Step 5 application files were untracked before 79229f4.",
        },
    }
    with open(os.path.join(OUT_DIR, "STEP7_BENCHMARK_SUMMARY.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Environment manifest
    manifest = {
        "git": {
            "branch": "feature/step7-benchmark",
            "optimized_commit": "6e63d0838199c4323616411ccc8622231d0f3df0",
            "historical_upstream_commit": "4a22412775adb6f97f22735647afee976b4638a0",
            "preserved_chain": ["4a22412", "79229f4", "4cca8ab", "d102dd9", "6e63d08"],
        },
        "hardware": {
            "os": platform.platform(),
            "cpu_model": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "gpu": "None (CUDA available: False)",
        },
        "software": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "onnxruntime": ort.__version__,
            "onnx_providers": ort.get_available_providers(),
        },
        "assets_sha256": [
            sha256_file("uploads/road1.mp4"),
            sha256_file("uploads/road2.mp4"),
            sha256_file("uploads/road3.mp4"),
            sha256_file("uploads/road4.mp4"),
            sha256_file("weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.onnx"),
            sha256_file("weights/emergency/best.onnx"),
        ],
    }
    with open(os.path.join(OUT_DIR, "STEP7_ENVIRONMENT_MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    # Ground truth & run matrix
    gt_matrix = {
        "road4_ground_truth": {
            "path": "uploads/road4.mp4",
            "resolution": "480x864",
            "fps": 60.0,
            "total_frames": 606,
            "duration_sec": 10.10,
            "ambulance_first_frame": 440,
            "ambulance_first_time_sec": 7.333,
            "ambulance_last_frame": 578,
            "ambulance_last_time_sec": 9.633,
            "total_visible_frames_detected": 71,
            "category_id": 100,
        },
        "roads_1_to_3_audit": {
            "road1": {"path": "uploads/road1.mp4", "res": "640x360", "fps": 25.0, "frames": 383, "dur_s": 15.32, "raw_emg_note": "1 isolated raw Emergency-V1 hit at frame 150 (score=0.618, cat=102) sampled at step=15; rejected by 3-of-5 confirmation."},
            "road2": {"path": "uploads/road2.mp4", "res": "3840x2160", "fps": 50.0, "frames": 2208, "dur_s": 44.16, "raw_emg_note": "2 raw Emergency-V1 hits at frames 1785 (0.856, cat=101) and 1800 (0.823, cat=101) around t=35.7s-36.0s; inspected per trial in detection_audit."},
            "road3": {"path": "uploads/road3.mp4", "res": "360x640", "fps": 29.94, "frames": 462, "dur_s": 15.43, "raw_emg_note": "0 raw emergency detections."},
        },
        "execution_order": [t["trial_id"] for t in trials],
        "playback_epoch_definition": "Epoch k begins at decoded local frame 1 after (k-1) EOF wraps; Road 4 wraps every 606 frames (10.10s).",
    }
    with open(os.path.join(OUT_DIR, "STEP7_GROUND_TRUTH_AND_RUN_MATRIX.json"), "w") as f:
        json.dump(gt_matrix, f, indent=2)

    print("SUMMARY_JSON_WRITTEN")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
