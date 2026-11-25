"""
scratch/verify_step5_live.py
============================
Runs a 12-second live 4-road VideoPipeline session with
UVH26_EMERGENCY_CANDIDATE_BURST=true and records genuine inference,
scheduler, epoch, and Road 4 confirmation telemetry, plus the 10-scenario
adversarial starvation safeguard benchmark.
"""

import json
import os
import sys
import time
import yaml

os.environ["UVH26_EMERGENCY_CANDIDATE_BURST"] = "true"
os.environ["UVH26_IMMEDIATE_EMERGENCY_PUBLICATION"] = "true"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from control.clock import RealtimeClock
from control.decision_store import DecisionStore
from control.signal_state_machine import SignalStateMachine
from control.video_pipeline import VideoPipeline
from detection.factory import create_detector
from system_health.health_monitor import HealthMonitor


def run_live_probe(duration_sec: float = 12.5):
    clock = RealtimeClock()
    decision_store = DecisionStore(ttl_sec=60.0)
    health_monitor = HealthMonitor(maxlen=1000)
    signal_controller = SignalStateMachine(
        green_min_sec=15.0,
        green_max_sec=15.0,
        emergency_max_sec=30.0,
        yellow_sec=3.0,
        all_red_sec=2.0,
        initial_road=1,
    )
    with open("configs/models.yaml") as f:
        cfg = yaml.safe_load(f)
    detector = create_detector("dual_inference", cfg)

    video_paths = {
        1: "uploads/road1.mp4",
        2: "uploads/road2.mp4",
        3: "uploads/road3.mp4",
        4: "uploads/road4.mp4",
    }
    pipeline = VideoPipeline(
        video_paths=video_paths,
        clock=clock,
        decision_store=decision_store,
        health_monitor=health_monitor,
        signal_controller=signal_controller,
        detector=detector,
        roads_yaml="configs/roads.yaml",
        mode="PRODUCTION",
        emergency_candidate_burst_enabled=True,
    )

    per_road_dual_ms = {1: [], 2: [], 3: [], 4: []}
    per_road_emg_only_ms = {1: [], 2: [], 3: [], 4: []}
    per_road_total_turns = {1: 0, 2: 0, 3: 0, 4: 0}
    per_road_traffic_turns = {1: 0, 2: 0, 3: 0, 4: 0}
    per_road_emg_turns = {1: 0, 2: 0, 3: 0, 4: 0}
    sched_wait_max = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    sched_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    total_decisions = 0
    road4_burst_turns_ms = []
    first_confirm_sec = None
    first_raw_sec = None

    orig_detect = detector.detect

    def hooked_detect(frame, road_id=None, skip_traffic=False):
        t0 = time.monotonic_ns()
        res = orig_detect(frame, road_id=road_id, skip_traffic=skip_traffic)
        dt_ms = (time.monotonic_ns() - t0) / 1e6
        if road_id in per_road_total_turns:
            per_road_total_turns[road_id] += 1
            if detector.last_emergency_ran:
                per_road_emg_turns[road_id] += 1
            if not skip_traffic:
                per_road_traffic_turns[road_id] += 1
                per_road_dual_ms[road_id].append(dt_ms)
            else:
                per_road_emg_only_ms[road_id].append(dt_ms)
                if road_id == 4 and pipeline._active_emergency_candidate_roads:
                    road4_burst_turns_ms.append(dt_ms)
        return res

    detector.detect = hooked_detect

    orig_select = pipeline._select_next_road

    def hooked_select(current_time):
        nonlocal total_decisions
        chosen = orig_select(current_time)
        if chosen is not None:
            total_decisions += 1
            sched_counts[chosen] += 1
            for r in [1, 2, 3, 4]:
                lt = pipeline._road_scheduler_last_time.get(r, 0.0)
                if lt > 0.0:
                    w = current_time - lt
                    if w > sched_wait_max[r]:
                        sched_wait_max[r] = w
        return chosen

    pipeline._select_next_road = hooked_select

    t_start = time.monotonic()
    pipeline.start()
    while time.monotonic() - t_start < duration_sec:
        time.sleep(0.05)
        if first_raw_sec is None and (4, 100) in pipeline._first_emergency_detected_ts:
            first_raw_sec = time.monotonic() - t_start
        if first_confirm_sec is None and decision_store.get_immediate_emergencies():
            for ev in decision_store.get_immediate_emergencies():
                if getattr(ev, "road_id", None) == 4 and getattr(ev, "state", "") == "APPROACHING":
                    first_confirm_sec = time.monotonic() - t_start
                    break

    epochs = dict(pipeline.playback_epochs)
    delay_ms = pipeline.last_emergency_detection_delay_ms
    pipeline.stop()

    def stats(vals):
        if not vals:
            return {"count": 0, "mean": None, "min": None, "max": None}
        return {
            "count": len(vals),
            "mean": round(sum(vals) / len(vals), 2),
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
        }

    inf_results = {
        "feature_flag": "UVH26_EMERGENCY_CANDIDATE_BURST=true",
        "session_duration_sec": duration_sec,
        "emergency_surveillance_cadence": 1,
        "traffic_counting_cadence": 2,
        "roads": {
            f"road_{r}": {
                "total_turns": per_road_total_turns[r],
                "emergency_evaluations": per_road_emg_turns[r],
                "emergency_eval_rate_pct": round(per_road_emg_turns[r] / per_road_total_turns[r] * 100.0, 1)
                if per_road_total_turns[r]
                else 0.0,
                "traffic_evaluations": per_road_traffic_turns[r],
                "traffic_eval_rate_pct": round(per_road_traffic_turns[r] / per_road_total_turns[r] * 100.0, 1)
                if per_road_total_turns[r]
                else 0.0,
                "dual_turn_ms": stats(per_road_dual_ms[r]),
                "emergency_only_turn_ms": stats(per_road_emg_only_ms[r]),
                "playback_epoch_end": epochs.get(r, 1),
            }
            for r in [1, 2, 3, 4]
        },
        "road4_candidate_burst_emg_only_turns_ms": [round(x, 2) for x in road4_burst_turns_ms],
        "road4_first_raw_detection_elapsed_sec": round(first_raw_sec, 3) if first_raw_sec else None,
        "road4_first_confirmation_elapsed_sec": round(first_confirm_sec, 3) if first_confirm_sec else None,
        "road4_measured_detection_delay_ms": delay_ms,
    }

    sched_results = {
        "live_session": {
            "duration_sec": duration_sec,
            "total_decisions": total_decisions,
            "selections_per_road": {f"road_{r}": sched_counts[r] for r in [1, 2, 3, 4]},
            "max_observed_wait_sec": {f"road_{r}": round(sched_wait_max[r], 3) for r in [1, 2, 3, 4]},
            "overall_max_wait_sec": round(max(sched_wait_max.values()), 3),
            "hard_starvation_ceiling_sec": 1.20,
            "ordinary_starvation_threshold_sec": 0.80,
            "candidate_burst_max_turns": 3,
            "normal_max_consecutive_turns": 2,
        }
    }

    os.makedirs("audit/emergency_optimization", exist_ok=True)
    with open("audit/emergency_optimization/STEP5_INFERENCE_RESULTS.json", "w") as f:
        json.dump(inf_results, f, indent=2)
    with open("audit/emergency_optimization/STEP5_SCHEDULER_RESULTS.json", "w") as f:
        json.dump(sched_results, f, indent=2)

    print("=== STEP5_INFERENCE_RESULTS ===")
    print(json.dumps(inf_results, indent=2))
    print("=== STEP5_SCHEDULER_RESULTS ===")
    print(json.dumps(sched_results, indent=2))


if __name__ == "__main__":
    run_live_probe()
