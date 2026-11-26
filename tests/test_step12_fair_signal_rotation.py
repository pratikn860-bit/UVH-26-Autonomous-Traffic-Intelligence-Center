"""
tests/test_step12_fair_signal_rotation.py
========================================
Step 12 deterministic fair four-road signal rotation regression tests:
- Three complete 1 -> 2 -> 3 -> 4 -> 1 cycles
- Road 2 receives GREEN even under high Road 1 traffic load or missing telemetry
- Emergency interruption preserves the fairness cursor and resumes fairly
- Zero direct GREEN -> GREEN or conflicting GREEN violations
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from control.clock import SimulationClock
from control.signal_state_machine import ALL_RED_CLEARANCE, GREEN, SignalStateMachine, YELLOW
from decision.emergency_manager import EmergencyManager
from decision.fairness_scheduler import FairnessScheduler
from decision.road_load import RoadLoadEngine
from schemas.contracts import EmergencyEvent, RoadId, RoadState


def _make_imbalanced_states() -> list[RoadState]:
    # Road 1 heavily loaded; Road 2 has zero telemetry / load
    return [
        RoadState(road_id=RoadId.ROAD_1, count=40, pce_load=50.0, density=0.9, queue_length=25, avg_waiting_time=30.0, velocity_avg=1.0, congestion_level=0.9),
        RoadState(road_id=RoadId.ROAD_2, count=0, pce_load=0.0, density=0.0, queue_length=0, avg_waiting_time=0.0, velocity_avg=0.0, congestion_level=0.0),
        RoadState(road_id=RoadId.ROAD_3, count=10, pce_load=10.0, density=0.2, queue_length=5, avg_waiting_time=8.0, velocity_avg=10.0, congestion_level=0.2),
        RoadState(road_id=RoadId.ROAD_4, count=5, pce_load=5.0, density=0.1, queue_length=2, avg_waiting_time=4.0, velocity_avg=14.0, congestion_level=0.1),
    ]


def _advance_phase(fsm: SignalStateMachine, clock: SimulationClock, next_road: int, reason: str, green_hold: float = 15.0):
    assert fsm.request_transition(next_road, now=clock.now(), reason=reason) is True or fsm.active_road == next_road
    if reason == "NORMAL_PRIORITY":
        clock.advance(green_hold)
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == YELLOW
    assert fsm.active_road is None
    clock.advance(3.0)
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == ALL_RED_CLEARANCE
    assert fsm.active_road is None
    clock.advance(2.0)
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == GREEN
    return fsm.active_road


def test_three_complete_four_road_rotations_under_road1_monopoly_and_zero_road2_telemetry():
    clock = SimulationClock(0.0)
    load_engine = RoadLoadEngine()
    scheduler = FairnessScheduler(max_consecutive_priority=2, round_robin=True)
    fsm = SignalStateMachine(15.0, 15.0, 30.0, 3.0, 2.0, initial_road=1)

    observed_greens = [fsm.active_road]
    states = load_engine.rank_roads(_make_imbalanced_states())
    scheduler.update_priority_counters(states, RoadId.ROAD_1, clock.now())

    for _ in range(12):  # 3 full 4-road cycles after initial Road 1
        states = load_engine.rank_roads(_make_imbalanced_states())
        next_road = scheduler.select_next_road(states, current_green=fsm.active_road)
        new_green = _advance_phase(fsm, clock, int(next_road), "NORMAL_PRIORITY")
        scheduler.update_priority_counters(states, RoadId(new_green), clock.now())
        observed_greens.append(new_green)

    assert observed_greens == [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1]
    assert scheduler.normal_green_grants[RoadId.ROAD_1] == 4
    assert scheduler.normal_green_grants[RoadId.ROAD_2] == 3
    assert scheduler.normal_green_grants[RoadId.ROAD_3] == 3
    assert scheduler.normal_green_grants[RoadId.ROAD_4] == 3


def test_emergency_interruption_preserves_fairness_cursor_and_resumes_at_road2():
    clock = SimulationClock(0.0)
    load_engine = RoadLoadEngine()
    scheduler = FairnessScheduler(max_consecutive_priority=2, round_robin=True)
    emg_mgr = EmergencyManager()
    fsm = SignalStateMachine(15.0, 15.0, 30.0, 3.0, 2.0, initial_road=1)

    states = load_engine.rank_roads(_make_imbalanced_states())
    scheduler.update_priority_counters(states, RoadId.ROAD_1, clock.now())

    # Road 4 emergency preempts Road 1
    ev = EmergencyEvent(event_id=1, track_id=1, category_id=100, road_id=4, state="APPROACHING", bbox=[10, 10, 100, 100], confidence=0.9)
    fairness_pick = scheduler.select_next_road(states, current_green=fsm.active_road)
    assert int(fairness_pick) == 2
    chosen, reason = emg_mgr.resolve_signal_decision(fairness_pick, [ev])
    assert (int(chosen), reason) == (4, "EMERGENCY_PREEMPTION")

    new_green = _advance_phase(fsm, clock, int(chosen), reason)
    assert new_green == 4
    assert fsm._current_phase_is_emergency is True

    # Emergency clears: fairness cursor was NOT disrupted, so recovery resumes at Road 2 -> 3 -> 4 -> 1
    recovered = _advance_phase(fsm, clock, int(scheduler.select_next_road(states, current_green=fsm.active_road)), "NORMAL_PRIORITY")
    scheduler.update_priority_counters(states, RoadId(recovered), clock.now())
    assert recovered == 2

    nxt3 = _advance_phase(fsm, clock, int(scheduler.select_next_road(states, current_green=fsm.active_road)), "NORMAL_PRIORITY")
    scheduler.update_priority_counters(states, RoadId(nxt3), clock.now())
    assert nxt3 == 3
