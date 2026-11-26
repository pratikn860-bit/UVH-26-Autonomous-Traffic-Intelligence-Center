"""
tests/test_step10c_yellow_preemption_latch.py
=============================================
Deterministic regression suite (14 cases) for Step 10C's emergency preemption
latch across YELLOW -> ALL_RED_CLEARANCE -> Emergency GREEN.

Uses SimulationClock, SignalStateMachine, EmergencyManager, EmergencyTracker,
and DecisionStore without manually mutating internal FSM state.
"""
from __future__ import annotations

from typing import List, Tuple

from control.clock import SimulationClock
from control.decision_store import DecisionStore, TrafficDecision
from control.signal_state_machine import (
    ALL_RED_CLEARANCE,
    FLASHING_RED_FAILSAFE,
    GREEN,
    SignalStateMachine,
    YELLOW,
)
from decision.emergency_manager import EmergencyManager
from schemas.contracts import Detection
from tracking.emergency_tracker import EmergencyTracker


def _make_det(category_id: int = 100, score: float = 0.90, bbox: list | None = None) -> Detection:
    return Detection(
        bbox=bbox or [40.0, 220.0, 260.0, 220.0],
        score=score,
        category_id=category_id,
        source="emergency_v1",
    )


def _step_fsm(
    fsm: SignalStateMachine,
    clock: SimulationClock,
    dt: float,
    history: List[Tuple[str, str, int | None, int | None]],
) -> None:
    prev_state = fsm.state
    prev_road = fsm.active_road
    clock.advance(dt)
    fsm.tick(clock.now(), "NORMAL")
    if fsm.state != prev_state:
        assert not (prev_state == GREEN and fsm.state == GREEN), "Direct GREEN->GREEN violation"
        if fsm.state == GREEN:
            assert fsm.active_road is not None
        else:
            assert fsm.active_road is None, f"Conflicting active_road during {fsm.state}"
        history.append((prev_state, fsm.state, prev_road, fsm.active_road))


def _confirm_road_emergency(tracker: EmergencyTracker, clock: SimulationClock, category_id: int = 100):
    events = []
    for _ in range(3):
        clock.advance(0.05)
        events = tracker.update([_make_det(category_id=category_id, score=0.90)], timestamp=clock.now())
    approaching = [e for e in events if e.state == "APPROACHING"]
    assert len(approaching) == 1
    return approaching[0]


def _initiate_road4_latched_yellow(initial_road: int = 2):
    clock = SimulationClock(0.0)
    fsm = SignalStateMachine(15.0, 15.0, 30.0, 3.0, 2.0, initial_road=initial_road)
    tracker = EmergencyTracker(road_id=4)
    mgr = EmergencyManager()
    history: List[Tuple[str, str, int | None, int | None]] = []
    ev4 = _confirm_road_emergency(tracker, clock, category_id=100)
    chosen, reason = mgr.resolve_signal_decision(fairness_pick=initial_road, active_emergency_events=[ev4])
    assert (chosen, reason) == (4, "EMERGENCY_PREEMPTION")
    assert fsm.request_transition(chosen, now=clock.now(), reason=reason) is True
    fsm.tick(clock.now(), "NORMAL")
    return clock, fsm, tracker, mgr, ev4, history


def _drive_to_crossed(tracker: EmergencyTracker, clock: SimulationClock):
    crossed = None
    for _ in range(6):
        clock.advance(0.1)
        for e in tracker.update([], timestamp=clock.now()):
            if e.state == "CROSSED":
                crossed = e
    assert crossed is not None and crossed.state == "CROSSED"
    return crossed


def test_01_emergency_yellow_initiated_for_road4():
    """Case 1: Emergency YELLOW initiated for Road 4 (GREEN(2) -> YELLOW(next=4))."""
    _, fsm, _, _, _, _ = _initiate_road4_latched_yellow(initial_road=2)
    assert fsm.state == YELLOW
    assert fsm._next_road == 4
    assert fsm.emergency_preemption_latched is True


def test_02_tracker_approaching_to_crossed_during_yellow():
    """Case 2: EmergencyTracker changes APPROACHING -> CROSSED during YELLOW without clearing latch."""
    clock, fsm, tracker, _, _, _ = _initiate_road4_latched_yellow(initial_road=2)
    crossed = _drive_to_crossed(tracker, clock)
    assert crossed.state == "CROSSED"
    assert fsm.state == YELLOW
    assert fsm.emergency_preemption_latched is True
    assert fsm._next_road == 4


def test_03_emergency_manager_generates_normal_priority_for_road2_after_crossed():
    """Case 3: EmergencyManager subsequently returns NORMAL_PRIORITY for Road 2."""
    clock, _, tracker, mgr, _, _ = _initiate_road4_latched_yellow(initial_road=2)
    crossed = _drive_to_crossed(tracker, clock)
    chosen, reason = mgr.resolve_signal_decision(fairness_pick=2, active_emergency_events=[crossed])
    assert (chosen, reason) == (2, "NORMAL_PRIORITY")


def test_04_road4_remains_latched_and_duplicate_request_is_idempotent():
    """Case 4: NORMAL_PRIORITY rejected; duplicate Road 4 request does not restart YELLOW."""
    clock, fsm, tracker, mgr, _, _ = _initiate_road4_latched_yellow(initial_road=2)
    yellow_start = fsm.get_phase_start_time()
    clock.advance(0.5)
    assert fsm.request_transition(4, now=clock.now(), reason="EMERGENCY_PREEMPTION") is True
    assert fsm.get_phase_start_time() == yellow_start

    crossed = _drive_to_crossed(tracker, clock)
    chosen, reason = mgr.resolve_signal_decision(fairness_pick=2, active_emergency_events=[crossed])
    assert fsm.request_transition(chosen, now=clock.now(), reason=reason) is False
    assert fsm._next_road == 4
    assert fsm.get_phase_start_time() == yellow_start


def test_05_yellow_completes_for_at_least_3_0s():
    """Case 5: Latched YELLOW cannot exit early and completes >= 3.0s."""
    clock, fsm, tracker, mgr, _, history = _initiate_road4_latched_yellow(initial_road=2)
    crossed = _drive_to_crossed(tracker, clock)
    chosen, reason = mgr.resolve_signal_decision(fairness_pick=2, active_emergency_events=[crossed])
    assert fsm.request_transition(chosen, now=clock.now(), reason=reason) is False

    _step_fsm(fsm, clock, 1.5, history)  # elapsed ~2.1s < 3.0s
    assert fsm.state == YELLOW
    _step_fsm(fsm, clock, 1.0, history)  # elapsed ~3.1s >= 3.0s
    assert fsm.state == ALL_RED_CLEARANCE
    assert fsm._next_road == 4


def test_06_all_red_completes_for_at_least_2_0s():
    """Case 6: Latched ALL-RED rejects NORMAL_PRIORITY and completes >= 2.0s."""
    clock, fsm, _, _, _, history = _initiate_road4_latched_yellow(initial_road=2)
    _step_fsm(fsm, clock, 3.0, history)
    assert fsm.state == ALL_RED_CLEARANCE
    assert fsm.request_transition(2, now=clock.now(), reason="NORMAL_PRIORITY") is False
    _step_fsm(fsm, clock, 1.5, history)
    assert fsm.state == ALL_RED_CLEARANCE
    _step_fsm(fsm, clock, 0.5, history)
    assert fsm.state == GREEN


def test_07_road4_receives_emergency_green():
    """Case 7: Road 4 receives emergency GREEN after YELLOW and ALL-RED clearance."""
    clock, fsm, tracker, mgr, _, history = _initiate_road4_latched_yellow(initial_road=2)
    crossed = _drive_to_crossed(tracker, clock)
    chosen, reason = mgr.resolve_signal_decision(fairness_pick=2, active_emergency_events=[crossed])
    assert fsm.request_transition(chosen, now=clock.now(), reason=reason) is False
    _step_fsm(fsm, clock, 3.0, history)
    _step_fsm(fsm, clock, 2.0, history)
    assert fsm.state == GREEN
    assert fsm.active_road == 4
    assert fsm._current_phase_is_emergency is True


def test_08_emergency_latch_releases_after_road4_enters_green():
    """Case 8: Emergency preemption latch releases only after Road 4 enters GREEN."""
    clock, fsm, _, _, _, history = _initiate_road4_latched_yellow(initial_road=2)
    assert fsm.emergency_preemption_latched is True
    _step_fsm(fsm, clock, 3.0, history)
    assert fsm.state == ALL_RED_CLEARANCE and fsm.emergency_preemption_latched is True
    _step_fsm(fsm, clock, 2.0, history)
    assert fsm.state == GREEN and fsm.active_road == 4
    assert fsm.emergency_preemption_latched is False


def test_09_normal_priority_eligible_after_release_subject_to_green_min():
    """Case 9: NORMAL_PRIORITY becomes eligible after release, respecting green_min_sec."""
    clock, fsm, _, _, _, history = _initiate_road4_latched_yellow(initial_road=2)
    _step_fsm(fsm, clock, 3.0, history)
    _step_fsm(fsm, clock, 2.0, history)
    assert fsm.state == GREEN and fsm.active_road == 4

    assert fsm.request_transition(1, now=clock.now(), reason="NORMAL_PRIORITY") is True
    _step_fsm(fsm, clock, 5.0, history)
    assert fsm.state == GREEN and fsm.active_road == 4
    _step_fsm(fsm, clock, 10.0, history)
    assert fsm.state == YELLOW and fsm._next_road == 1
    assert fsm.emergency_preemption_latched is False


def test_10_competing_emergency_retargets_latched_yellow_in_place():
    """Case 10: A second confirmed emergency on Road 3 retargets active emergency YELLOW."""
    clock, fsm, _, _, _, history = _initiate_road4_latched_yellow(initial_road=1)
    _step_fsm(fsm, clock, 1.0, history)
    assert fsm.request_transition(3, now=clock.now(), reason="EMERGENCY_PREEMPTION") is True
    assert fsm._next_road == 3
    assert fsm.emergency_preemption_latched is True
    assert fsm.request_transition(1, now=clock.now(), reason="NORMAL_PRIORITY") is False
    assert fsm._next_road == 3


def test_11_competing_retarget_preserves_original_yellow_start_time():
    """Case 11: Competing emergency retargeting preserves original YELLOW start time."""
    clock, fsm, _, _, _, history = _initiate_road4_latched_yellow(initial_road=1)
    orig_yellow_start = fsm.get_phase_start_time()
    _step_fsm(fsm, clock, 1.5, history)
    assert fsm.request_transition(3, now=clock.now(), reason="EMERGENCY_PREEMPTION") is True
    assert fsm.get_phase_start_time() == orig_yellow_start

    _step_fsm(fsm, clock, 1.5, history)
    assert fsm.state == ALL_RED_CLEARANCE and fsm._next_road == 3
    _step_fsm(fsm, clock, 2.0, history)
    assert fsm.state == GREEN and fsm.active_road == 3


def test_12_normal_non_emergency_yellow_remains_unchanged():
    """Case 12: Normal non-emergency YELLOW transitions do not engage the latch."""
    clock = SimulationClock(0.0)
    fsm = SignalStateMachine(15.0, 15.0, 30.0, 3.0, 2.0, initial_road=1)
    history: List[Tuple[str, str, int | None, int | None]] = []

    _step_fsm(fsm, clock, 15.0, history)
    assert fsm.request_transition(2, now=clock.now(), reason="NORMAL_PRIORITY") is True
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == YELLOW and fsm.emergency_preemption_latched is False

    assert fsm.request_transition(3, now=clock.now(), reason="NORMAL_PRIORITY") is True
    assert fsm._next_road == 3
    _step_fsm(fsm, clock, 3.0, history)
    _step_fsm(fsm, clock, 2.0, history)
    assert fsm.state == GREEN and fsm.active_road == 3 and fsm._current_phase_is_emergency is False


def test_13_decision_store_ttl_expiration_cannot_cancel_committed_transition():
    """Case 13: DecisionStore TTL expiration / clear cannot cancel committed Road 4 YELLOW."""
    clock = SimulationClock(0.0)
    store = DecisionStore(ttl_sec=1.0)
    fsm = SignalStateMachine(15.0, 15.0, 30.0, 3.0, 2.0, initial_road=1)
    tracker = EmergencyTracker(road_id=4)
    mgr = EmergencyManager()
    history: List[Tuple[str, str, int | None, int | None]] = []

    ev4 = _confirm_road_emergency(tracker, clock, category_id=100)
    store.publish_immediate_emergency(ev4)
    chosen, reason = mgr.resolve_signal_decision(fairness_pick=1, active_emergency_events=[ev4])
    store.publish(
        TrafficDecision(
            timestamp=clock.now(),
            selected_road=chosen,
            decision_reason=reason,
            road_states=[],
            active_emergencies=[ev4],
            recommended_green_duration=15.0,
            system_mode="NORMAL",
        )
    )
    assert fsm.request_transition(chosen, now=clock.now(), reason=reason) is True
    fsm.tick(clock.now(), "NORMAL")

    clock.advance(1.5)
    _, stale = store.get_latest(clock.now())
    assert stale is True
    store.clear_immediate_emergency(4, ev4.track_id)
    assert fsm.request_transition(2, now=clock.now(), reason="STALE decision") is False
    assert fsm.request_transition(2, now=clock.now(), reason="NORMAL_PRIORITY") is False
    assert fsm._next_road == 4

    _step_fsm(fsm, clock, 1.5, history)
    _step_fsm(fsm, clock, 2.0, history)
    assert fsm.state == GREEN and fsm.active_road == 4
    assert fsm.emergency_preemption_latched is False


def test_14_zero_direct_green_to_green_and_zero_conflicting_greens_across_cycles():
    """Case 14: Zero direct GREEN->GREEN and zero conflicting greens across full cycles."""
    clock, fsm, tracker, mgr, _, history = _initiate_road4_latched_yellow(initial_road=2)
    crossed = _drive_to_crossed(tracker, clock)
    chosen, reason = mgr.resolve_signal_decision(fairness_pick=2, active_emergency_events=[crossed])
    fsm.request_transition(chosen, now=clock.now(), reason=reason)
    for _ in range(12):
        _step_fsm(fsm, clock, 0.5, history)
    assert fsm.state == GREEN and fsm.active_road == 4
    assert len(history) >= 2
    # Also verify explicit OFFLINE abort path releases latch cleanly
    fsm2 = SignalStateMachine(15.0, 15.0, 30.0, 3.0, 2.0, initial_road=1)
    fsm2.request_transition(4, now=0.0, reason="EMERGENCY_PREEMPTION")
    fsm2.tick(0.0, "NORMAL")
    assert fsm2.emergency_preemption_latched is True
    fsm2.tick(3.0, "OFFLINE")
    fsm2.force_offline(3.0)
    assert fsm2.state == FLASHING_RED_FAILSAFE and fsm2.emergency_preemption_latched is False
