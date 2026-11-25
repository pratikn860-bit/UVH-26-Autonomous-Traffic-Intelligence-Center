"""
scratch/run_step7_benchmark.py
==============================
Orchestrates the Step 7 comparative 10-run paired benchmark between:
  - Control/Ablation (6e63d08, Flags OFF) in isolated _bench_control/
  - Optimized        (6e63d08, Flags ON)  in isolated _bench_optimized/

Runs alternating paired trials (control_01, optimized_01, ... control_10, optimized_10)
in fresh isolated Python subprocesses and writes STEP7_BENCHMARK_RAW_RUNS.json.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_OUT = os.path.join(REPO_ROOT, "audit", "emergency_optimization", "STEP7_BENCHMARK_RAW_RUNS.json")
WORKER_SCRIPT = os.path.join(REPO_ROOT, "scratch", "step7_trial_worker.py")

RUNTIME_DIRS = [
    "schemas",
    "system_health",
    "decision",
    "analytics",
    "control",
    "detection",
    "tracking",
    "dashboard",
    "backend-api",
    "configs",
    "uploads",
    "weights",
]


def prepare_isolated_dir(target_dir: str) -> None:
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
    os.makedirs(target_dir, exist_ok=True)
    for d in RUNTIME_DIRS:
        src = os.path.join(REPO_ROOT, d)
        dst = os.path.join(target_dir, d)
        if os.path.exists(src):
            shutil.copytree(
                src,
                dst,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "custom", "*.pth"),
            )


def run_one_trial(
    workdir: str,
    config_name: str,
    trial_id: str,
    horizon_sec: float,
    tmp_json: str,
) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        WORKER_SCRIPT,
        "--workdir", workdir,
        "--config-name", config_name,
        "--trial-id", trial_id,
        "--horizon-sec", str(horizon_sec),
        "--out-json", tmp_json,
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=int(horizon_sec + 60))
    elapsed = round(time.monotonic() - t0, 2)
    if proc.returncode != 0 or not os.path.exists(tmp_json):
        return {
            "trial_id": trial_id,
            "config": config_name,
            "status": "INFRA_FAILURE",
            "returncode": proc.returncode,
            "elapsed_sec": elapsed,
            "stderr_tail": proc.stderr[-1000:] if proc.stderr else "",
            "stdout_tail": proc.stdout[-1000:] if proc.stdout else "",
        }
    with open(tmp_json, "r") as f:
        data = json.load(f)
    data["subprocess_elapsed_sec"] = elapsed
    return data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 1 quick 15s smoke trial")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--horizon-sec", type=float, default=62.0)
    args = parser.parse_args()

    ctrl_dir = os.path.join(REPO_ROOT, "_bench_control")
    opt_dir = os.path.join(REPO_ROOT, "_bench_optimized")
    tmp_dir = os.path.join(REPO_ROOT, "_bench_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    print("Preparing isolated benchmark directories (_bench_control, _bench_optimized)...")
    prepare_isolated_dir(ctrl_dir)
    prepare_isolated_dir(opt_dir)
    print("Isolated directories ready.")

    if args.smoke:
        out = os.path.join(tmp_dir, "smoke.json")
        res = run_one_trial(opt_dir, "optimized_on", "smoke_01", 15.0, out)
        print(json.dumps(res, indent=2))
        return 0 if res.get("status") != "INFRA_FAILURE" else 1

    runs: List[Dict[str, Any]] = []
    for i in range(1, args.trials + 1):
        for cfg_name, wdir in [("control_off", ctrl_dir), ("optimized_on", opt_dir)]:
            tid = f"{cfg_name}_{i:02d}"
            out_file = os.path.join(tmp_dir, f"{tid}.json")
            print(f"\n>>> Starting {tid} (horizon={args.horizon_sec}s)...", flush=True)
            res = run_one_trial(wdir, cfg_name, tid, args.horizon_sec, out_file)
            runs.append(res)
            with open(RAW_OUT, "w") as f:
                json.dump({"mode": "Mode B (Controlled Feature-Flag Ablation on 6e63d08)", "trials": runs}, f, indent=2)
            print(
                f"<<< Finished {tid}: status={res.get('status')} "
                f"loop1={res.get('loop1_confirmed')} "
                f"T0->T2={res.get('latencies_ms', {}).get('T0_to_T2')}ms "
                f"T0->T4={res.get('latencies_ms', {}).get('T0_to_T4')}ms",
                flush=True,
            )

    print(f"\nAll {len(runs)} trials saved to {RAW_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
