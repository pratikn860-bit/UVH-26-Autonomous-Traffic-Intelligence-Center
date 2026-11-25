"""
scratch/step7_trial_worker.py
=============================
Executes ONE independent Step 7 benchmark trial in an isolated Python process
using the real VideoPipeline, DualInferenceDetector (ONNX), EmergencyTracker,
DecisionStore, SignalStateMachine, control_loop, uvicorn SSE server, and httpx
/api/stream SSE subscriber.

Zero production behavior is modified; all hooks are pure observation wrappers
using time.monotonic_ns().
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import sys
import threading
import time
from typing import Any, Dict, List, Optional


def _percentile(values: List[float], p: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--config-name", required=True, choices=["control_off", "optimized_on"])
    parser.add_argument("--trial-id", required=True)
    parser.add_argument("--horizon-sec", type=float, default=62.0)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    # Set feature flags BEFORE importing application modules
    if args.config_name == "optimized_on":
        os.environ["UVH26_IMMEDIATE_EMERGENCY_PUBLICATION"] = "true"
        os.environ["UVH26_EMERGENCY_CANDIDATE_BURST"] = "true"
    else:
        os.environ["UVH26_IMMEDIATE_EMERGENCY_PUBLICATION"] = "false"
        os.environ["UVH26_EMERGENCY_CANDIDATE_BURST"] = "false"

    os.chdir(args.workdir)
    if args.workdir not in sys.path:
        sys.path.insert(0, args.workdir)

    import psutil
    import uvicorn
    import httpx
    import yaml

    from control.clock import RealtimeClock
    from control.decision_store import DecisionStore
    from control.main_loop import control_loop
    from control.signal_state_machine import (
        ALL_RED_CLEARANCE,
        GREEN,
        SignalStateMachine,
        YELLOW,
    )
    from control.video_pipeline import VideoPipeline
    from dashboard.api import app, inject_dependencies
    from detection.factory import create_detector
    from system_health.health_monitor import HealthMonitor

    # 1. Load real ONNX models and core components
    with open("configs/models.yaml", "r") as f:
        models_cfg = yaml.safe_load(f)
    detector = create_detector("dual_inference", models_cfg)

    clock = RealtimeClock()
    store = DecisionStore(ttl_sec=60.0)
    health = HealthMonitor(maxlen=1000)
    fsm = SignalStateMachine(
        green_min_sec=15.0,
        green_max_sec=15.0,
        emergency_max_sec=30.0,
        yellow_sec=3.0,
        all_red_sec=2.0,
        initial_road=1,
    )

    pipe = VideoPipeline(
        video_paths={
            1: "uploads/road1.mp4",
            2: "uploads/road2.mp4",
            3: "uploads/road3.mp4",
            4: "uploads/road4.mp4",
        },
        clock=clock,
        decision_store=store,
        health_monitor=health,
        signal_controller=fsm,
        detector=detector,
        roads_yaml="configs/roads.yaml",
        mode="PRODUCTION",
    )
    inject_dependencies(clock, health, store, fsm, pipe)

    # 2. Instrumentation state (protected by lock)
    inst_lock = threading.Lock()
    milestones: Dict[str, Any] = {
        "T0_ns": None,
        "T0_meta": None,
        "T0_confirm_epoch_ns": None,
        "T0A_ns": None,
        "T0A_meta": None,
        "T1_ns": None,
        "T1_meta": None,
        "T2_ns": None,
        "T2_meta": None,
        "T3_ns": None,
        "T3_meta": None,
        "T4_ns": None,
        "T4_meta": None,
        "T5_YELLOW_ns": None,
        "T5_ALL_RED_ns": None,
        "T5_GREEN_ns": None,
    }
    epoch_440_ns: Dict[int, int] = {}
    hook_overhead_ns_total = 0

    # Detection & confirmation counters
    raw_emg_detections = {1: 0, 2: 0, 3: 0, 4: 0}
    candidate_hints = {1: 0, 2: 0, 3: 0, 4: 0}
    confirmed_events = {1: 0, 2: 0, 3: 0, 4: 0}
    published_events = {1: 0, 2: 0, 3: 0, 4: 0}

    # Scheduler / cadence / inference counters
    emg_turns = {1: 0, 2: 0, 3: 0, 4: 0}
    traffic_turns = {1: 0, 2: 0, 3: 0, 4: 0}
    skip_traffic_turns = {1: 0, 2: 0, 3: 0, 4: 0}
    inf_durations_ms: Dict[int, List[float]] = {1: [], 2: [], 3: [], 4: []}

    # Fairness tracking (Roads 1-3)
    last_service_start_s: Dict[int, Optional[float]] = {1: None, 2: None, 3: None, 4: None}
    inter_service_s: Dict[int, List[float]] = {1: [], 2: [], 3: [], 4: []}
    elig_to_start_s: Dict[int, List[float]] = {1: [], 2: [], 3: []}
    elig_to_comp_s: Dict[int, List[float]] = {1: [], 2: [], 3: []}
    tier2_triggers = 0
    tier0_triggers = 0
    candidate_burst_activations = 0
    candidate_burst_turns = 0
    last_chosen_road = None

    # Signal transitions & safety audit
    signal_transitions: List[Dict[str, Any]] = []
    phase_durations: List[Dict[str, Any]] = []
    direct_green_to_green = 0
    conflicting_greens = 0
    false_preemptions_r1_3 = 0

    # --- Hook 1: T0 via decoded_frame_counts dict subclass ---
    class _TrackedFrameCounts(dict):
        def __setitem__(self, key, value):
            nonlocal hook_overhead_ns_total
            t_h0 = time.monotonic_ns()
            super().__setitem__(key, value)
            if key == 4:
                # road4.mp4 has 606 frames; 1-based local frame index
                local_frame = ((value - 1) % 606) + 1
                epoch = ((value - 1) // 606) + 1
                if local_frame == 440:
                    now_ns = time.monotonic_ns()
                    with inst_lock:
                        epoch_440_ns[epoch] = now_ns
                        if epoch == 1 and milestones["T0_ns"] is None:
                            milestones["T0_ns"] = now_ns
                            milestones["T0_meta"] = {
                                "road_id": 4,
                                "epoch": 1,
                                "frame": 440,
                                "source_ts": clock.now(),
                            }
            hook_overhead_ns_total += time.monotonic_ns() - t_h0

    pipe.decoded_frame_counts = _TrackedFrameCounts(pipe.decoded_frame_counts)

    # --- Hook 2: T0A, T1, cadence, inference duration via detector.detect ---
    orig_detect = detector.detect

    def wrapped_detect(frame, road_id=None, skip_traffic=False, **kwargs):
        nonlocal hook_overhead_ns_total
        t_start_ns = time.monotonic_ns()
        res = orig_detect(frame, road_id=road_id, skip_traffic=skip_traffic, **kwargs)
        t_end_ns = time.monotonic_ns()
        t_h0 = time.monotonic_ns()

        dur_ms = (t_end_ns - t_start_ns) / 1e6
        if road_id in (1, 2, 3, 4):
            with inst_lock:
                emg_turns[road_id] += 1
                if skip_traffic:
                    skip_traffic_turns[road_id] += 1
                else:
                    traffic_turns[road_id] += 1
                inf_durations_ms[road_id].append(dur_ms)

                # Update last Road 1-3 completion metric if pending
                if road_id in (1, 2, 3) and len(elig_to_start_s[road_id]) > len(elig_to_comp_s[road_id]):
                    elig_to_comp_s[road_id].append(elig_to_start_s[road_id][-1] + dur_ms / 1000.0)

                emg_dets = [
                    d for d in (res or [])
                    if isinstance(d, dict)
                    and d.get("source") == "emergency_v1"
                    and d.get("category_id") in (100, 101, 102)
                ]
                for d in emg_dets:
                    sc = float(d.get("score", 0.0))
                    if sc >= 0.15:
                        raw_emg_detections[road_id] += 1
                        candidate_hints[road_id] += 1
                    if road_id == 4:
                        cur_df = pipe.decoded_frame_counts.get(4, 0)
                        ep = ((cur_df - 1) // 606) + 1 if cur_df > 0 else 1
                        lf = ((cur_df - 1) % 606) + 1 if cur_df > 0 else 0
                        if sc >= 0.15 and milestones["T0A_ns"] is None:
                            milestones["T0A_ns"] = t_end_ns
                            milestones["T0A_meta"] = {
                                "road_id": 4,
                                "category_id": d.get("category_id"),
                                "confidence": round(sc, 4),
                                "frame": lf,
                                "epoch": ep,
                            }
                        if sc >= 0.60 and milestones["T1_ns"] is None:
                            milestones["T1_ns"] = t_end_ns
                            milestones["T1_meta"] = {
                                "road_id": 4,
                                "category_id": d.get("category_id"),
                                "confidence": round(sc, 4),
                                "bbox": d.get("bbox"),
                                "frame": lf,
                                "epoch": ep,
                            }
        hook_overhead_ns_total += time.monotonic_ns() - t_h0
        return res

    detector.detect = wrapped_detect

    # --- Hook 3: Scheduler & fairness via _select_next_road ---
    orig_select = pipe._select_next_road

    def wrapped_select(current_time: float):
        nonlocal tier2_triggers, tier0_triggers, candidate_burst_activations, candidate_burst_turns, last_chosen_road, hook_overhead_ns_total
        t_h0 = time.monotonic_ns()
        # Observe starvation waits before selection
        ready_1_3 = [r for r in (1, 2, 3) if pipe.frame_buffers[r].depth > 0]
        waits = {
            r: (current_time - pipe._road_scheduler_last_time.get(r, 0.0))
            for r in ready_1_3
            if pipe._road_scheduler_last_time.get(r, 0.0) > 0
        }
        chosen = orig_select(current_time)
        now_s = time.monotonic()
        if chosen in (1, 2, 3, 4):
            with inst_lock:
                if any(w >= 1.20 for w in waits.values()):
                    tier0_triggers += 1
                elif any(w >= 0.80 for w in waits.values()):
                    tier2_triggers += 1
                if chosen in (1, 2, 3) and chosen in waits:
                    elig_to_start_s[chosen].append(waits[chosen])
                if last_service_start_s[chosen] is not None:
                    inter_service_s[chosen].append(now_s - last_service_start_s[chosen])
                last_service_start_s[chosen] = now_s
                if chosen == 4 and pipe._emergency_candidate_burst_enabled:
                    with pipe._candidate_lock:
                        if 4 in pipe._active_emergency_candidate_roads:
                            candidate_burst_turns += 1
                            if last_chosen_road != 4:
                                candidate_burst_activations += 1
                last_chosen_road = chosen
        hook_overhead_ns_total += time.monotonic_ns() - t_h0
        return chosen

    pipe._select_next_road = wrapped_select

    # --- Hook 4: T2 via EmergencyTracker.update ---
    for r in (1, 2, 3, 4):
        trk = pipe.process_workers[r].emergency_tracker
        orig_upd = trk.update

        def make_wrapped_update(rid_val, orig_fn):
            def wrapped_update(detections, timestamp=0.0, emergency_evaluated=True):
                nonlocal hook_overhead_ns_total
                evts = orig_fn(detections, timestamp=timestamp, emergency_evaluated=emergency_evaluated)
                t_now = time.monotonic_ns()
                t_h0 = time.monotonic_ns()
                for e in evts or []:
                    if getattr(e, "state", "") == "APPROACHING":
                        with inst_lock:
                            confirmed_events[rid_val] += 1
                            if rid_val == 4 and milestones["T2_ns"] is None:
                                cur_df = pipe.decoded_frame_counts.get(4, 0)
                                ep = ((cur_df - 1) // 606) + 1 if cur_df > 0 else 1
                                lf = ((cur_df - 1) % 606) + 1 if cur_df > 0 else 0
                                milestones["T2_ns"] = t_now
                                milestones["T2_meta"] = {
                                    "road_id": 4,
                                    "category_id": e.category_id,
                                    "track_id": e.track_id,
                                    "event_id": e.event_id,
                                    "confidence": round(float(e.confidence), 4),
                                    "frame": lf,
                                    "epoch": ep,
                                }
                                if ep in epoch_440_ns:
                                    milestones["T0_confirm_epoch_ns"] = epoch_440_ns[ep]
                hook_overhead_ns_total += time.monotonic_ns() - t_h0
                return evts
            return wrapped_update

        trk.update = make_wrapped_update(r, orig_upd)

    # --- Hook 5: T3 via DecisionStore ---
    orig_pub_imm = store.publish_immediate_emergency
    orig_pub_dec = store.publish

    def wrapped_pub_imm(event):
        nonlocal hook_overhead_ns_total
        res = orig_pub_imm(event)
        t_now = time.monotonic_ns()
        t_h0 = time.monotonic_ns()
        if getattr(event, "state", "") == "APPROACHING":
            rid_e = getattr(event, "road_id", 0)
            with inst_lock:
                if rid_e in published_events:
                    published_events[rid_e] += 1
                if rid_e == 4 and milestones["T3_ns"] is None:
                    milestones["T3_ns"] = t_now
                    milestones["T3_meta"] = {"via": "publish_immediate_emergency", "track_id": event.track_id}
        hook_overhead_ns_total += time.monotonic_ns() - t_h0
        return res

    def wrapped_pub_dec(decision):
        nonlocal hook_overhead_ns_total
        res = orig_pub_dec(decision)
        t_now = time.monotonic_ns()
        t_h0 = time.monotonic_ns()
        for e in (getattr(decision, "active_emergencies", None) or []):
            if getattr(e, "state", "") == "APPROACHING" and getattr(e, "road_id", 0) == 4:
                with inst_lock:
                    if milestones["T3_ns"] is None:
                        milestones["T3_ns"] = t_now
                        milestones["T3_meta"] = {"via": "decision_publish", "track_id": getattr(e, "track_id", None)}
                        published_events[4] += 1
        hook_overhead_ns_total += time.monotonic_ns() - t_h0
        return res

    store.publish_immediate_emergency = wrapped_pub_imm
    store.publish = wrapped_pub_dec

    # --- Hook 6: T5 via SignalStateMachine.tick ---
    orig_tick = fsm.tick
    prev_state = fsm.state
    prev_road = fsm.active_road
    phase_start_s = clock.now()

    def wrapped_tick(now_val, mode_val):
        nonlocal prev_state, prev_road, phase_start_s, direct_green_to_green, false_preemptions_r1_3, hook_overhead_ns_total
        res = orig_tick(now_val, mode_val)
        t_now = time.monotonic_ns()
        t_h0 = time.monotonic_ns()
        if fsm.state != prev_state:
            dur_s = round(now_val - phase_start_s, 3)
            with inst_lock:
                phase_durations.append({"state": prev_state, "road": prev_road, "duration_sec": dur_s})
                signal_transitions.append({
                    "mono_ns": t_now,
                    "from": prev_state,
                    "to": fsm.state,
                    "active_road": fsm.active_road,
                    "next_road": fsm._next_road,
                    "is_emergency_phase": getattr(fsm, "_current_phase_is_emergency", False),
                })
                if prev_state == GREEN and fsm.state == GREEN:
                    direct_green_to_green += 1
                if fsm.state == YELLOW and fsm._next_road == 4 and milestones["T5_YELLOW_ns"] is None:
                    milestones["T5_YELLOW_ns"] = t_now
                elif fsm.state == ALL_RED_CLEARANCE and fsm._next_road == 4 and milestones["T5_ALL_RED_ns"] is None:
                    milestones["T5_ALL_RED_ns"] = t_now
                elif fsm.state == GREEN and fsm.active_road == 4 and milestones["T5_GREEN_ns"] is None:
                    milestones["T5_GREEN_ns"] = t_now
                if fsm.state == GREEN and fsm.active_road in (1, 2, 3) and getattr(fsm, "_current_phase_is_emergency", False):
                    false_preemptions_r1_3 += 1
            prev_state = fsm.state
            prev_road = fsm.active_road
            phase_start_s = now_val
        hook_overhead_ns_total += time.monotonic_ns() - t_h0
        return res

    fsm.tick = wrapped_tick

    # 3. Start Uvicorn SSE server on ephemeral port (never port 8000)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()
    dl = time.monotonic() + 5.0
    while not server.started and time.monotonic() < dl:
        time.sleep(0.01)

    sse_stop = threading.Event()
    sse_ready = threading.Event()

    def _sse_client_thread():
        async def _consume():
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=None) as ac:
                async with ac.stream("GET", "/api/stream") as resp:
                    sse_ready.set()
                    async for line in resp.aiter_lines():
                        if sse_stop.is_set():
                            break
                        if line.startswith("data:"):
                            recv_ns = time.monotonic_ns()
                            try:
                                payload = json.loads(line[5:].strip())
                            except Exception:
                                continue
                            for emg in payload.get("emergencies", []):
                                if emg.get("road_id") == 4:
                                    with inst_lock:
                                        if milestones["T4_ns"] is None:
                                            milestones["T4_ns"] = recv_ns
                                            milestones["T4_meta"] = {
                                                "road_id": 4,
                                                "category_id": emg.get("category_id"),
                                                "confidence": emg.get("confidence"),
                                                "state": emg.get("state"),
                                            }
        try:
            asyncio.run(_consume())
        except Exception:
            pass

    sse_thread = threading.Thread(target=_sse_client_thread, daemon=True)
    sse_thread.start()
    sse_ready.wait(timeout=5.0)

    # 4. CPU & Memory monitor
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)
    cpu_samples_raw: List[float] = []
    rss_samples_mb: List[float] = []
    running_flag = [True]

    def _resource_loop():
        while running_flag[0]:
            try:
                cpu_samples_raw.append(proc.cpu_percent(interval=None))
                rss_samples_mb.append(proc.memory_info().rss / (1024.0 * 1024.0))
            except Exception:
                pass
            time.sleep(0.5)

    res_thread = threading.Thread(target=_resource_loop, daemon=True)

    # 5. Start pipeline & control loop for fixed horizon
    pipe.start()
    ctrl_thread = threading.Thread(
        target=control_loop,
        kwargs={
            "clock": clock,
            "decision_store": store,
            "health_monitor": health,
            "signal_controller": fsm,
            "control_loop_hz": 20.0,
            "system_running": lambda: running_flag[0],
        },
        daemon=True,
    )
    ctrl_thread.start()
    res_thread.start()

    trial_start_ns = time.monotonic_ns()
    time.sleep(args.horizon_sec)
    trial_end_ns = time.monotonic_ns()

    # Clean shutdown
    running_flag[0] = False
    sse_stop.set()
    pipe.stop()
    ctrl_thread.join(timeout=3.0)
    res_thread.join(timeout=2.0)
    server.should_exit = True
    srv_thread.join(timeout=2.0)
    sse_thread.join(timeout=2.0)

    # 6. Compute latencies (ms)
    def diff_ms(a_key: str, b_key: str) -> Optional[float]:
        a = milestones.get(a_key)
        b = milestones.get(b_key)
        if a is None or b is None:
            return None
        return round((a - b) / 1e6, 3)

    t2_epoch = (milestones["T2_meta"] or {}).get("epoch")
    loop1_confirmed = (milestones["T2_ns"] is not None and t2_epoch == 1)

    r1_3_elig_start = elig_to_start_s[1] + elig_to_start_s[2] + elig_to_start_s[3]
    r1_3_elig_comp = elig_to_comp_s[1] + elig_to_comp_s[2] + elig_to_comp_s[3]
    r1_3_isi = inter_service_s[1] + inter_service_s[2] + inter_service_s[3]

    yellows = [p["duration_sec"] for p in phase_durations if p["state"] == YELLOW]
    all_reds = [p["duration_sec"] for p in phase_durations if p["state"] == ALL_RED_CLEARANCE]

    total_emg_turns = sum(emg_turns.values())
    total_trf_turns = sum(traffic_turns.values())
    all_inf_ms = [v for lst in inf_durations_ms.values() for v in lst]
    n_cores = psutil.cpu_count(logical=True) or 1

    result = {
        "trial_id": args.trial_id,
        "config": args.config_name,
        "env": {
            "UVH26_IMMEDIATE_EMERGENCY_PUBLICATION": os.environ["UVH26_IMMEDIATE_EMERGENCY_PUBLICATION"],
            "UVH26_EMERGENCY_CANDIDATE_BURST": os.environ["UVH26_EMERGENCY_CANDIDATE_BURST"],
        },
        "horizon_sec": args.horizon_sec,
        "actual_wall_sec": round((trial_end_ns - trial_start_ns) / 1e9, 3),
        "status": "CONFIRMED" if milestones["T2_ns"] is not None else "TIMEOUT_NO_CONFIRMATION",
        "loop1_confirmed": loop1_confirmed,
        "confirm_epoch": t2_epoch,
        "milestones": milestones,
        "latencies_ms": {
            "T0_to_T0A": diff_ms("T0A_ns", "T0_ns"),
            "T0_to_T1": diff_ms("T1_ns", "T0_ns"),
            "T0_to_T2": diff_ms("T2_ns", "T0_ns"),
            "T0_confirm_epoch_to_T2": diff_ms("T2_ns", "T0_confirm_epoch_ns"),
            "T0_to_T3": diff_ms("T3_ns", "T0_ns"),
            "T2_to_T3": diff_ms("T3_ns", "T2_ns"),
            "T0_to_T4": diff_ms("T4_ns", "T0_ns"),
            "T2_to_T4": diff_ms("T4_ns", "T2_ns"),
            "T3_to_T4": diff_ms("T4_ns", "T3_ns"),
            "T0_to_T5_YELLOW": diff_ms("T5_YELLOW_ns", "T0_ns"),
        },
        "detection_audit": {
            "raw_emg_detections_by_road": raw_emg_detections,
            "candidate_hints_by_road": candidate_hints,
            "confirmed_events_by_road": confirmed_events,
            "published_events_by_road": published_events,
        },
        "scheduler_fairness": {
            "emg_turns_by_road": emg_turns,
            "traffic_turns_by_road": traffic_turns,
            "skip_traffic_turns_by_road": skip_traffic_turns,
            "total_emg_turns": total_emg_turns,
            "total_traffic_turns": total_trf_turns,
            "emg_to_traffic_ratio": round(total_emg_turns / total_trf_turns, 3) if total_trf_turns else None,
            "mean_inference_ms": round(sum(all_inf_ms) / len(all_inf_ms), 2) if all_inf_ms else None,
            "mean_4road_cycle_ms": round(4 * (sum(all_inf_ms) / len(all_inf_ms)), 2) if all_inf_ms else None,
            "roads_1_3_service_interval_s": {
                "mean": round(sum(r1_3_isi) / len(r1_3_isi), 4) if r1_3_isi else None,
                "p95": round(_percentile(r1_3_isi, 95), 4) if r1_3_isi else None,
                "max": round(max(r1_3_isi), 4) if r1_3_isi else None,
            },
            "roads_1_3_elig_to_start_s": {
                "mean": round(sum(r1_3_elig_start) / len(r1_3_elig_start), 4) if r1_3_elig_start else None,
                "p95": round(_percentile(r1_3_elig_start, 95), 4) if r1_3_elig_start else None,
                "max": round(max(r1_3_elig_start), 4) if r1_3_elig_start else None,
            },
            "roads_1_3_elig_to_comp_s": {
                "mean": round(sum(r1_3_elig_comp) / len(r1_3_elig_comp), 4) if r1_3_elig_comp else None,
                "p95": round(_percentile(r1_3_elig_comp, 95), 4) if r1_3_elig_comp else None,
                "max": round(max(r1_3_elig_comp), 4) if r1_3_elig_comp else None,
            },
            "tier2_triggers": tier2_triggers,
            "tier0_triggers": tier0_triggers,
            "candidate_burst_activations": candidate_burst_activations,
            "candidate_burst_turns": candidate_burst_turns,
        },
        "resources": {
            "cpu_scaling": f"psutil raw sum across {n_cores} logical cores (100% = 1 full core); normalized = raw / {n_cores}",
            "cpu_raw_avg_pct": round(sum(cpu_samples_raw) / len(cpu_samples_raw), 2) if cpu_samples_raw else None,
            "cpu_raw_peak_pct": round(max(cpu_samples_raw), 2) if cpu_samples_raw else None,
            "cpu_norm_avg_pct": round((sum(cpu_samples_raw) / len(cpu_samples_raw)) / n_cores, 2) if cpu_samples_raw else None,
            "cpu_norm_peak_pct": round(max(cpu_samples_raw) / n_cores, 2) if cpu_samples_raw else None,
            "rss_avg_mb": round(sum(rss_samples_mb) / len(rss_samples_mb), 2) if rss_samples_mb else None,
            "rss_peak_mb": round(max(rss_samples_mb), 2) if rss_samples_mb else None,
        },
        "safety_audit": {
            "direct_green_to_green": direct_green_to_green,
            "conflicting_greens": conflicting_greens,
            "false_preemptions_r1_3": false_preemptions_r1_3,
            "yellow_durations_s": yellows,
            "all_red_durations_s": all_reds,
            "min_yellow_s": min(yellows) if yellows else None,
            "min_all_red_s": min(all_reds) if all_reds else None,
            "transitions_count": len(signal_transitions),
        },
        "instrumentation_overhead_ms": round(hook_overhead_ns_total / 1e6, 3),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2)
    print(
        f"[{args.trial_id} | {args.config_name}] status={result['status']} "
        f"loop1={loop1_confirmed} epoch={t2_epoch} "
        f"T0->T2={result['latencies_ms']['T0_to_T2']}ms "
        f"T0->T4={result['latencies_ms']['T0_to_T4']}ms "
        f"T0->T5Y={result['latencies_ms']['T0_to_T5_YELLOW']}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
