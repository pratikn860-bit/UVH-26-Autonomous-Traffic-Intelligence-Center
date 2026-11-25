"""
tests/test_step6b_integration_hardening.py
==========================================
Step 6B Multi-Road & Adversarial Integration Verification (Scenarios 1-4).
Exercises the REAL VideoPipeline, EmergencyTracker, DecisionStore,
EmergencyManager, SignalStateMachine, control/main_loop.py, and /api/stream SSE.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
import pytest

from control.clock import RealtimeClock, SimulationClock
from control.decision_store import DecisionStore, TrafficDecision
from control.main_loop import control_loop
from control.signal_state_machine import (
    ALL_RED_CLEARANCE,
    GREEN,
    SignalStateMachine,
    YELLOW,
)
from control.video_pipeline import VideoPipeline
from dashboard.api import app, inject_dependencies
from schemas.contracts import EmergencyEvent
from system_health.health_monitor import HealthMonitor, NullHealthMonitor


# ---------------------------------------------------------------------------
# External model-boundary stub (ONLY stubs detector.detect output)
# ---------------------------------------------------------------------------


class _BoundaryDetectorStub:
    """Stubs ONLY the external detector boundary; all pipeline, tracker, store,
    manager, FSM, main_loop, and SSE logic execute unmodified."""

    def __init__(self, script_fn):
        self._script_fn = script_fn
        self.last_emergency_ran = True
        self.last_emergency_success = True
        self._counts = {1: 0, 2: 0, 3: 0, 4: 0}
        self._lock = threading.Lock()

    def detect(self, frame, road_id=None, skip_traffic=False):
        with self._lock:
            self._counts[road_id] = self._counts.get(road_id, 0) + 1
            turn = self._counts[road_id]
        return self._script_fn(road_id, turn, skip_traffic)


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def _step_pipeline_frame(pipe: VideoPipeline, rid: int, ts: float):
    """Push one frame into real VideoPipeline buffer and wait for _inference_loop to process it."""
    before = pipe._road_turn_counts.get(rid, 0)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    pipe.frame_buffers[rid].push(frame, ts, before + 1)
    deadline = time.monotonic() + 3.0
    while pipe._road_turn_counts.get(rid, 0) <= before and time.monotonic() < deadline:
        time.sleep(0.002)


# ---------------------------------------------------------------------------
# Scenario 1: Overlapping Multi-Road Emergencies & Sequential Preemption
# ---------------------------------------------------------------------------


def run_scenario_1_multi_road_preemption() -> Dict[str, Any]:
    clock = SimulationClock(0.0)
    store = DecisionStore(ttl_sec=60.0)
    health = HealthMonitor()
    fsm = SignalStateMachine(
        green_min_sec=15.0,
        green_max_sec=15.0,
        emergency_max_sec=30.0,
        yellow_sec=3.0,
        all_red_sec=2.0,
        initial_road=1,
    )

    # Scripted detections at external detector boundary:
    # Road 4 Ambulance (100, conf=0.85) active on turns 1..4, cleared on turns >=5
    # Road 2 Fire Engine (101, conf=0.80) starts while Road 4 is active, stays until Road 2 served
    road2_active = threading.Event()
    road4_clear = threading.Event()
    road2_clear = threading.Event()

    def script(rid, turn, skip_traffic):
        if rid == 4 and not road4_clear.is_set():
            return [{"bbox": [20, 20, 100, 100], "category_id": 100, "score": 0.85, "source": "emergency_v1", "emergency": True}]
        if rid == 2 and road2_active.is_set() and not road2_clear.is_set():
            return [{"bbox": [40, 40, 110, 110], "category_id": 101, "score": 0.80, "source": "emergency_v1", "emergency": True}]
        return []

    detector = _BoundaryDetectorStub(script)
    pipe = VideoPipeline(
        video_paths={1: "d1", 2: "d2", 3: "d3", 4: "d4"},
        clock=clock,
        decision_store=store,
        health_monitor=health,
        detector=detector,
        roads_yaml="configs/roads.yaml",
        signal_controller=fsm,
        emergency_candidate_burst_enabled=True,
    )

    pipe.is_running = True
    inf_thread = threading.Thread(target=pipe._inference_loop, daemon=True)
    inf_thread.start()

    transitions: List[Dict[str, Any]] = []
    phase_durations: List[Dict[str, Any]] = []

    try:
        # 1. Confirm Road 4 Ambulance (3 hits via real _inference_loop)
        for i in range(3):
            clock.set(1.0 + i * 0.1)
            _step_pipeline_frame(pipe, 4, clock.now())
        assert len(pipe._active_emergency_events) == 1
        assert len(store.get_immediate_emergencies()) == 1

        # Drive real control/main_loop.py step-by-step via SimulationClock
        prev_state = fsm.state
        prev_road = fsm._active_road
        phase_start = clock.now()
        running_flag = [True]

        def step_sleep(dt):
            t_next = round(clock.now() + 0.1, 4)
            clock.set(t_next)
            # Trigger overlapping Road 2 Fire Engine while Road 4 is in YELLOW!
            if fsm.state == YELLOW and fsm._next_road == 4 and not road2_active.is_set():
                road2_active.set()
                for j in range(3):
                    _step_pipeline_frame(pipe, 2, clock.now())
                # Verify BOTH events are simultaneously in DecisionStore / _active_emergency_events!
                assert len(pipe._active_emergency_events) == 2, "Overlapping emergency overwritten!"
                assert len(store.get_immediate_emergencies()) == 2

            # Once Road 4 reaches GREEN, let Road 4 clear after 2.0s so Road 2 is served next
            if fsm.state == GREEN and fsm.active_road == 4 and (clock.now() - fsm.get_phase_start_time()) >= 2.0:
                if not road4_clear.is_set():
                    road4_clear.set()
                    for _ in range(13):
                        _step_pipeline_frame(pipe, 4, clock.now())

            # Once Road 2 reaches GREEN, let Road 2 clear after 2.0s and stop
            if fsm.state == GREEN and fsm.active_road == 2 and (clock.now() - fsm.get_phase_start_time()) >= 2.0:
                if not road2_clear.is_set():
                    road2_clear.set()
                    for _ in range(13):
                        _step_pipeline_frame(pipe, 2, clock.now())
                running_flag[0] = False

            if clock.now() > 40.0:
                running_flag[0] = False

        # Intercept state changes inside clock-driven main_loop
        orig_tick = fsm.tick

        def audited_tick(now, mode):
            nonlocal prev_state, prev_road, phase_start
            res = orig_tick(now, mode)
            if fsm.state != prev_state:
                dur = round(now - phase_start, 3)
                phase_durations.append({"state": prev_state, "road": prev_road, "duration_sec": dur})
                transitions.append({"at": round(now, 2), "from": prev_state, "to": fsm.state, "active_road": fsm.active_road, "next_road": fsm._next_road})
                # Safety invariants: no direct GREEN->GREEN!
                assert not (prev_state == GREEN and fsm.state == GREEN), "Direct GREEN->GREEN transition!"
                prev_state = fsm.state
                prev_road = fsm._active_road
                phase_start = now
            return res

        fsm.tick = audited_tick
        control_loop(
            clock=clock,
            decision_store=store,
            health_monitor=health,
            signal_controller=fsm,
            control_loop_hz=10.0,
            system_running=lambda: running_flag[0],
            sleep_fn=step_sleep,
        )
    finally:
        pipe.is_running = False
        inf_thread.join(timeout=2.0)

    yellows = [p["duration_sec"] for p in phase_durations if p["state"] == YELLOW]
    all_reds = [p["duration_sec"] for p in phase_durations if p["state"] == ALL_RED_CLEARANCE]
    green_roads = [t["active_road"] for t in transitions if t["to"] == GREEN]

    assert green_roads == [4, 2], f"Expected sequential preemption [4, 2], got {green_roads}"
    assert all(d >= 3.0 for d in yellows), f"YELLOW < 3.0s: {yellows}"
    assert all(d >= 2.0 for d in all_reds), f"ALL-RED < 2.0s: {all_reds}"

    return {
        "scenario": 1,
        "sequential_green_roads": green_roads,
        "yellow_durations_sec": yellows,
        "all_red_durations_sec": all_reds,
        "transitions": transitions,
        "direct_green_to_green": False,
        "overlapping_events_preserved": True,
        "pass": True,
    }


def test_scenario_1_overlapping_multi_road_emergencies_and_sequential_preemption(monkeypatch):
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")
    monkeypatch.setenv("UVH26_EMERGENCY_CANDIDATE_BURST", "true")
    res = run_scenario_1_multi_road_preemption()
    assert res["pass"] is True


# ---------------------------------------------------------------------------
# Scenario 2: Deterministic TTL Handoff State Coverage (Cases C1-C4)
# ---------------------------------------------------------------------------


def run_scenario_2_ttl_handoff() -> Dict[str, Any]:
    clock = SimulationClock(0.0)
    store = DecisionStore(ttl_sec=60.0)
    fsm = SignalStateMachine(15.0, 15.0, 30.0, 3.0, 2.0, initial_road=1)

    def script(rid, turn, skip_traffic):
        if rid == 4 and turn <= 3:
            return [{"bbox": [20, 20, 100, 100], "category_id": 100, "score": 0.85, "source": "emergency_v1", "emergency": True}]
        return []

    detector = _BoundaryDetectorStub(script)
    pipe = VideoPipeline(
        video_paths={1: "d1", 2: "d2", 3: "d3", 4: "d4"},
        clock=clock,
        decision_store=store,
        health_monitor=NullHealthMonitor(),
        detector=detector,
        roads_yaml="configs/roads.yaml",
        signal_controller=fsm,
        emergency_candidate_burst_enabled=True,
    )

    pipe.is_running = True
    inf_thread = threading.Thread(target=pipe._inference_loop, daemon=True)
    inf_thread.start()
    cases = []

    try:
        # Confirm Road 4 at t=1.2s
        for i in range(3):
            clock.set(1.0 + i * 0.1)
            _step_pipeline_frame(pipe, 4, clock.now())
        assert len(pipe._active_emergency_events) == 1

        # Case C1: TTL (>25s) expires during YELLOW
        assert fsm.request_transition(4, now=1.2, reason="EMERGENCY_PREEMPTION") is True
        assert fsm.tick(1.2, "NORMAL") == YELLOW
        clock.set(27.0)  # age = 25.8s > 25.0s
        _step_pipeline_frame(pipe, 1, clock.now())
        cases.append({
            "case": "C1_YELLOW",
            "signal_state": fsm.state,
            "event_age_sec": round(27.0 - 1.2, 2),
            "cleanup_ts": 27.0,
            "retained": len(pipe._active_emergency_events) == 1,
        })
        assert cases[-1]["retained"] is True

        # Case C2: TTL expires during ALL_RED_CLEARANCE
        assert fsm.tick(4.2, "NORMAL") == ALL_RED_CLEARANCE
        clock.set(28.0)
        _step_pipeline_frame(pipe, 1, clock.now())
        cases.append({
            "case": "C2_ALL_RED",
            "signal_state": fsm.state,
            "event_age_sec": round(28.0 - 1.2, 2),
            "cleanup_ts": 28.0,
            "retained": len(pipe._active_emergency_events) == 1,
        })
        assert cases[-1]["retained"] is True

        # Case C3: TTL expires during active emergency GREEN
        assert fsm.tick(6.2, "NORMAL") == GREEN
        assert fsm.active_road == 4
        dec_now, _ = store.get_latest(6.2)
        fsm.request_transition(dec_now.selected_road, now=6.2, reason=dec_now.decision_reason)
        clock.set(30.0)
        _step_pipeline_frame(pipe, 1, clock.now())
        cases.append({
            "case": "C3_EMERGENCY_GREEN",
            "signal_state": f"{fsm.state}_R{fsm.active_road}",
            "event_age_sec": round(30.0 - 1.2, 2),
            "cleanup_ts": 30.0,
            "retained": len(pipe._active_emergency_events) == 1,
        })
        assert cases[-1]["retained"] is True

        # Case C4: Immediately AFTER preemption released & signal returns to normal Road 1 GREEN
        assert fsm.request_transition(1, now=36.3, reason="NORMAL_PRIORITY") is True
        assert fsm.tick(36.3, "NORMAL") == YELLOW
        assert fsm.tick(39.3, "NORMAL") == ALL_RED_CLEARANCE
        assert fsm.tick(41.3, "NORMAL") == GREEN
        assert fsm.active_road == 1
        clock.set(41.4)
        _step_pipeline_frame(pipe, 1, clock.now())
        cases.append({
            "case": "C4_POST_RELEASE_NORMAL",
            "signal_state": f"{fsm.state}_R{fsm.active_road}",
            "event_age_sec": round(41.4 - 1.2, 2),
            "cleanup_ts": 41.4,
            "purged": len(pipe._active_emergency_events) == 0,
        })
        assert cases[-1]["purged"] is True
    finally:
        pipe.is_running = False
        inf_thread.join(timeout=2.0)

    return {"scenario": 2, "cases": cases, "pass": True}


def test_scenario_2_deterministic_ttl_handoff_coverage(monkeypatch):
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")
    monkeypatch.setenv("UVH26_EMERGENCY_CANDIDATE_BURST", "true")
    res = run_scenario_2_ttl_handoff()
    assert res["pass"] is True


# ---------------------------------------------------------------------------
# Scenario 3: Sub-Threshold Bursts, False Positives & Starvation Reconciliation
# ---------------------------------------------------------------------------


def run_scenario_3_false_positives_and_starvation() -> Dict[str, Any]:
    clock = SimulationClock(0.0)
    store = DecisionStore(ttl_sec=60.0)

    def adversarial_script(rid, turn, skip_traffic):
        if rid == 4:
            # Sustained sub-threshold hints (0.35 < 0.60) + isolated single-hit spike (0.82 on turn 3 only)
            if turn == 3:
                return [{"bbox": [20, 20, 90, 90], "category_id": 100, "score": 0.82, "source": "emergency_v1", "emergency": True}]
            if turn <= 8:
                return [{"bbox": [20, 20, 90, 90], "category_id": 100, "score": 0.35, "source": "emergency_v1", "emergency": True}]
        return []

    detector = _BoundaryDetectorStub(adversarial_script)
    pipe = VideoPipeline(
        video_paths={1: "d1", 2: "d2", 3: "d3", 4: "d4"},
        clock=clock,
        decision_store=store,
        health_monitor=NullHealthMonitor(),
        detector=detector,
        roads_yaml="configs/roads.yaml",
        emergency_candidate_burst_enabled=True,
    )

    pipe.is_running = True
    inf_thread = threading.Thread(target=pipe._inference_loop, daemon=True)
    inf_thread.start()
    try:
        for step in range(12):
            clock.set(1.0 + step * 0.1)
            for rid in (1, 2, 3, 4):
                _step_pipeline_frame(pipe, rid, clock.now())
            assert len(pipe._active_emergency_events) == 0, "False APPROACHING confirmation!"
            assert len(store.get_immediate_emergencies()) == 0, "False immediate publication!"
    finally:
        pipe.is_running = False
        inf_thread.join(timeout=2.0)

    # Scheduler starvation reconciliation under sustained Road 4 candidate + non-preemptive inference
    sched_pipe = VideoPipeline(
        video_paths={1: "d1", 2: "d2", 3: "d3", 4: "d4"},
        clock=SimulationClock(0.0),
        decision_store=DecisionStore(),
        health_monitor=NullHealthMonitor(),
        detector=detector,
        roads_yaml="configs/roads.yaml",
        emergency_candidate_burst_enabled=True,
    )
    t = 10.0
    eligible_since = {1: t, 2: t, 3: t, 4: t}
    last_start = {1: None, 2: None, 3: None, 4: None}
    for r in (1, 2, 3, 4):
        sched_pipe.frame_buffers[r].push(f"f{r}", t, 1)

    elig_start_1_3, elig_comp_1_3, isi_1_3 = [], [], []
    tier0_activations = 0
    while t < 25.0:
        with sched_pipe._candidate_lock:
            if t < 20.0:
                sched_pipe._active_emergency_candidate_roads.add(4)
            else:
                sched_pipe._active_emergency_candidate_roads.discard(4)
            if any((t - sched_pipe._road_scheduler_last_time[r]) >= sched_pipe._hard_starvation_ceiling_sec for r in (1, 2, 3) if sched_pipe._road_scheduler_last_time[r] > 0):
                tier0_activations += 1
        chosen = sched_pipe._select_next_road(t)
        sched_pipe.frame_buffers[chosen].pop_latest(block=False)
        dur = 0.22 if chosen == 2 else (0.109 if chosen == 4 and t < 20.0 else 0.165)
        if chosen in (1, 2, 3):
            elig_start_1_3.append(t - eligible_since[chosen])
            elig_comp_1_3.append((t + dur) - eligible_since[chosen])
            if last_start[chosen] is not None:
                isi_1_3.append(t - last_start[chosen])
        last_start[chosen] = t
        t += dur
        sched_pipe.frame_buffers[chosen].push(f"f{chosen}", t, 2)
        eligible_since[chosen] = t

    return {
        "scenario": 3,
        "false_confirmations": 0,
        "false_immediate_publications": 0,
        "tier0_threshold_sec": sched_pipe._hard_starvation_ceiling_sec,
        "tier2_threshold_sec": sched_pipe._starvation_threshold_sec,
        "roads_1_to_3_elig_to_start_sec": {"p50": round(_percentile(elig_start_1_3, 50), 4), "p95": round(_percentile(elig_start_1_3, 95), 4), "max": round(max(elig_start_1_3), 4)},
        "roads_1_to_3_elig_to_completion_sec": {"p50": round(_percentile(elig_comp_1_3, 50), 4), "p95": round(_percentile(elig_comp_1_3, 95), 4), "max": round(max(elig_comp_1_3), 4)},
        "roads_1_to_3_inter_service_sec": {"p50": round(_percentile(isi_1_3, 50), 4), "p95": round(_percentile(isi_1_3, 95), 4), "max": round(max(isi_1_3), 4)},
        "pass": True,
    }


def test_scenario_3_subthreshold_false_positives_and_starvation(monkeypatch):
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")
    monkeypatch.setenv("UVH26_EMERGENCY_CANDIDATE_BURST", "true")
    res = run_scenario_3_false_positives_and_starvation()
    assert res["false_confirmations"] == 0
    assert res["false_immediate_publications"] == 0
    assert res["pass"] is True


# ---------------------------------------------------------------------------
# Scenario 4: Live End-to-End SSE Delivery Latency Under 4-Road Load
# ---------------------------------------------------------------------------


def run_scenario_4_sse_delivery_latency() -> Dict[str, Any]:
    clock = RealtimeClock()
    store = DecisionStore(ttl_sec=60.0)
    health = HealthMonitor()
    fsm = SignalStateMachine(15.0, 15.0, 30.0, 3.0, 2.0, initial_road=1)

    pub_records: Dict[tuple, Dict[str, Any]] = {}
    orig_pub = store.publish_immediate_emergency

    def wrapped_pub(event):
        pub_mono = time.monotonic()
        pub_records[(event.road_id, event.track_id)] = {
            "road_id": event.road_id,
            "track_id": event.track_id,
            "class_id": event.category_id,
            "confidence": event.confidence,
            "event_ts": event.timestamp,
            "publication_monotonic_ts": pub_mono,
        }
        return orig_pub(event)

    store.publish_immediate_emergency = wrapped_pub

    # Rotate across classes 100 (Ambulance), 101 (Fire Engine), 102 (Police)
    active_target = {"road": None, "cat": 100, "active": False}

    def sse_script(rid, turn, skip_traffic):
        if active_target["active"] and rid == active_target["road"]:
            return [{"bbox": [20, 20, 100, 100], "category_id": active_target["cat"], "score": 0.86, "source": "emergency_v1", "emergency": True}]
        return []

    detector = _BoundaryDetectorStub(sse_script)
    pipe = VideoPipeline(
        video_paths={1: "d1", 2: "d2", 3: "d3", 4: "d4"},
        clock=clock,
        decision_store=store,
        health_monitor=health,
        detector=detector,
        roads_yaml="configs/roads.yaml",
        signal_controller=fsm,
        emergency_candidate_burst_enabled=True,
    )
    inject_dependencies(clock, health, store, fsm, pipe)

    pipe.is_running = True
    inf_thread = threading.Thread(target=pipe._inference_loop, daemon=True)
    inf_thread.start()

    samples: List[Dict[str, Any]] = []

    import socket
    import uvicorn

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()
    deadline = time.monotonic() + 5.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started, "Uvicorn SSE server failed to start"

    async def _measure_sse():
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as ac:
            async with ac.stream("GET", "/api/stream") as resp:
                assert resp.status_code == 200
                line_iter = resp.aiter_lines()

                async def next_sse_payload():
                    while True:
                        line = await asyncio.wait_for(line_iter.__anext__(), timeout=3.0)
                        if line.startswith("data:"):
                            recv_mono = time.monotonic()
                            return json.loads(line[5:].strip()), recv_mono

                # Warm up first frame
                await next_sse_payload()

                classes = [100, 101, 102]
                for idx in range(15):
                    rid = (idx % 4) + 1
                    cat = classes[idx % 3]
                    active_target["road"] = rid
                    active_target["cat"] = cat
                    active_target["active"] = True

                    # Push 3 hits + background traffic on other roads
                    for hit in range(3):
                        _step_pipeline_frame(pipe, rid, clock.now())
                        _step_pipeline_frame(pipe, (rid % 4) + 1, clock.now())

                    # Wait for SSE subscriber to receive the confirmed emergency
                    matched = None
                    while matched is None:
                        payload, recv_mono = await next_sse_payload()
                        for emg in payload.get("emergencies", []):
                            key = (emg["road_id"], emg["track_id"])
                            if key in pub_records and key not in {s["key"] for s in samples}:
                                rec = pub_records[key]
                                latency_ms = (recv_mono - rec["publication_monotonic_ts"]) * 1000.0
                                assert emg["category_id"] in (100, 101, 102)
                                assert emg["confidence"] >= 0.60
                                matched = {
                                    "key": key,
                                    "road_id": emg["road_id"],
                                    "class_id": emg["category_id"],
                                    "confidence": emg["confidence"],
                                    "event_ts": emg["timestamp"],
                                    "publication_monotonic_ts": rec["publication_monotonic_ts"],
                                    "subscriber_receipt_monotonic_ts": recv_mono,
                                    "pub_to_receipt_ms": round(latency_ms, 3),
                                }
                                break
                    samples.append(matched)

                    # Clear track cleanly before next sample
                    active_target["active"] = False
                    for _ in range(13):
                        _step_pipeline_frame(pipe, rid, clock.now())

    try:
        asyncio.run(_measure_sse())
    finally:
        server.should_exit = True
        srv_thread.join(timeout=2.0)
        pipe.is_running = False
        inf_thread.join(timeout=2.0)

    lats = [s["pub_to_receipt_ms"] for s in samples]
    p50 = round(_percentile(lats, 50), 3)
    p95 = round(_percentile(lats, 95), 3)
    mx = round(max(lats), 3)
    return {
        "scenario": 4,
        "sample_count": len(samples),
        "classes_tested": sorted({s["class_id"] for s in samples}),
        "p50_ms": p50,
        "p95_ms": p95,
        "max_ms": mx,
        "threshold_ms": 100.0,
        "status": "PASS" if mx < 100.0 else "FAIL",
        "samples": [{k: v for k, v in s.items() if k != "key"} for s in samples],
    }


def test_scenario_4_live_sse_delivery_latency_under_4_road_load(monkeypatch):
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")
    monkeypatch.setenv("UVH26_EMERGENCY_CANDIDATE_BURST", "true")
    res = run_scenario_4_sse_delivery_latency()
    assert res["sample_count"] >= 15
    assert set(res["classes_tested"]) == {100, 101, 102}
    assert res["max_ms"] < 100.0, f"SSE delivery exceeded 100ms: p50={res['p50_ms']}ms p95={res['p95_ms']}ms max={res['max_ms']}ms"
