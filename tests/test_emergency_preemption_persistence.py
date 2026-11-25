"""
tests/test_emergency_preemption_persistence.py
================================================
Covers the two-part fix for UVH-26 Issue 1 & Issue 3:

Issue 1 — EMERGENCY PREEMPTION PERSISTENCE
  The EmergencyTracker.update() contract is: it only returns EmergencyEvent
  objects when a STATE TRANSITION occurs (UNCONFIRMED→APPROACHING, etc.).
  On all subsequent stable frames where the ambulance is confirmed-APPROACHING
  but not transitioning, update() returns [].

  Before the fix: VideoPipeline._inference_loop was accumulating only the
  per-frame transition list into active_emg, which is empty on stable frames,
  so resolve_signal_decision() received an empty list and returned NORMAL_PRIORITY.

  After the fix: the pipeline maintains _active_emergency_events (a persistent
  dict keyed by track_id) that is upserted on APPROACHING/CROSSED and cleared
  on CLEARED.  resolve_signal_decision() receives the full active set every frame.

Issue 3 — FAIRNESS ORTHOGONALITY AFTER EMERGENCY CLEARS
  Emergency preemption cycles must NOT consume or reset fairness counters.
  After the emergency clears, normal fairness rotation resumes from exactly
  where it left off (not reset, not stuck at the cap).
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from schemas.contracts import RoadId, EmergencyEvent, RoadState
from decision.emergency_manager import EmergencyManager
from decision.fairness_scheduler import FairnessScheduler
from configs.constants import MIN_EMERGENCY_CONFIDENCE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_approaching_event(
    event_id: int,
    track_id: int,
    road_id: RoadId,
    confidence: float = 0.80,
) -> EmergencyEvent:
    return EmergencyEvent(
        event_id=event_id,
        track_id=track_id,
        category_id=100,
        road_id=road_id,
        state="APPROACHING",
        bbox=[100.0, 100.0, 50.0, 50.0],
        confidence=confidence,
        timestamp=1.0,
    )


def _make_cleared_event(
    event_id: int,
    track_id: int,
    road_id: RoadId,
) -> EmergencyEvent:
    return EmergencyEvent(
        event_id=event_id,
        track_id=track_id,
        category_id=100,
        road_id=road_id,
        state="CLEARED",
        bbox=[100.0, 100.0, 50.0, 50.0],
        confidence=0.80,
        timestamp=5.0,
        cleared_reason="crossed_exit",
    )


def _make_road_state(road_id: RoadId, score: float = 1.0) -> RoadState:
    return RoadState(
        road_id=road_id,
        count=1,
        pce_load=score,
        density=0.1,
        queue_length=1,
        avg_waiting_time=1.0,
        velocity_avg=1.0,
        congestion_level=0.1,
        road_load_score=score,
    )


# ---------------------------------------------------------------------------
# Issue 1 tests: persistent active emergency set
# ---------------------------------------------------------------------------

class TestPersistentActiveEmergencySet:
    """
    Simulate the _active_emergency_events dict that VideoPipeline now maintains,
    and verify that resolve_signal_decision() fires preemption on every frame,
    not just the transition frame.
    """

    def test_preemption_fires_on_approaching_transition_frame(self):
        """First frame: APPROACHING event fires, preemption should activate."""
        manager = EmergencyManager()
        active_set: dict = {}

        # Simulate: EmergencyTracker returns APPROACHING on frame 3 (first confirmation)
        transition_events = [_make_approaching_event(1, 10, RoadId.ROAD_4, 0.82)]
        for e in transition_events:
            if e.state == "CLEARED":
                active_set.pop(e.track_id, None)
            else:
                active_set[e.track_id] = e

        active_emg = list(active_set.values())
        chosen, reason = manager.resolve_signal_decision(RoadId.ROAD_1, active_emg)

        assert reason == "EMERGENCY_PREEMPTION"
        assert chosen == RoadId.ROAD_4

    def test_preemption_fires_on_all_subsequent_stable_frames(self):
        """
        After the APPROACHING transition, EmergencyTracker returns [] for N stable
        frames.  The persistent set ensures preemption still fires every frame.
        """
        manager = EmergencyManager()
        active_set: dict = {}

        # Frame 3: APPROACHING transition
        transition_events = [_make_approaching_event(1, 10, RoadId.ROAD_4, 0.82)]
        for e in transition_events:
            active_set[e.track_id] = e

        # Frames 4..20: EmergencyTracker returns [] (stable APPROACHING, no transition)
        for frame_idx in range(4, 21):
            stable_events = []  # << tracker returns nothing on stable frames
            for e in stable_events:
                if e.state == "CLEARED":
                    active_set.pop(e.track_id, None)
                else:
                    active_set[e.track_id] = e

            active_emg = list(active_set.values())
            chosen, reason = manager.resolve_signal_decision(RoadId.ROAD_1, active_emg)

            assert reason == "EMERGENCY_PREEMPTION", (
                f"Frame {frame_idx}: expected EMERGENCY_PREEMPTION but got {reason}. "
                "Persistent active set is not working correctly."
            )
            assert chosen == RoadId.ROAD_4, (
                f"Frame {frame_idx}: expected Road 4 but got {chosen}"
            )

    def test_preemption_stops_after_cleared(self):
        """
        Once CLEARED arrives, the event is removed from the active set, and
        normal fairness resumes on the next frame.
        """
        manager = EmergencyManager()
        active_set: dict = {}

        # Setup: ambulance is APPROACHING on Road 4
        active_set[10] = _make_approaching_event(1, 10, RoadId.ROAD_4, 0.82)

        # Simulate 5 stable frames where preemption fires
        for _ in range(5):
            active_emg = list(active_set.values())
            _, reason = manager.resolve_signal_decision(RoadId.ROAD_1, active_emg)
            assert reason == "EMERGENCY_PREEMPTION"

        # CLEARED event arrives — remove from active set
        cleared = _make_cleared_event(1, 10, RoadId.ROAD_4)
        active_set.pop(cleared.track_id, None)

        # Next frame: no active emergencies, fairness pick should win
        active_emg = list(active_set.values())
        chosen, reason = manager.resolve_signal_decision(RoadId.ROAD_1, active_emg)
        assert reason == "NORMAL_PRIORITY"
        assert chosen == RoadId.ROAD_1

    def test_multiple_emergencies_cleared_independently(self):
        """Two simultaneous emergencies; clearing one keeps the other active."""
        manager = EmergencyManager()
        active_set: dict = {}

        active_set[10] = _make_approaching_event(1, 10, RoadId.ROAD_4, 0.82)
        active_set[20] = _make_approaching_event(2, 20, RoadId.ROAD_3, 0.75)

        # Both active → Road 4 wins (higher confidence)
        active_emg = list(active_set.values())
        chosen, reason = manager.resolve_signal_decision(RoadId.ROAD_1, active_emg)
        assert reason == "EMERGENCY_PREEMPTION"
        assert chosen == RoadId.ROAD_4

        # Clear Road 4 track
        active_set.pop(10, None)

        # Road 3 still active → should still preempt
        active_emg = list(active_set.values())
        chosen, reason = manager.resolve_signal_decision(RoadId.ROAD_1, active_emg)
        assert reason == "EMERGENCY_PREEMPTION"
        assert chosen == RoadId.ROAD_3

        # Clear Road 3 track
        active_set.pop(20, None)

        # No emergencies → fairness wins
        active_emg = list(active_set.values())
        chosen, reason = manager.resolve_signal_decision(RoadId.ROAD_1, active_emg)
        assert reason == "NORMAL_PRIORITY"


# ---------------------------------------------------------------------------
# Issue 3 tests: fairness orthogonality
# ---------------------------------------------------------------------------

class TestFairnessOrthogonalityAfterEmergency:
    """
    Emergency cycles must not consume or reset fairness counters.
    After the emergency clears, fairness rotation resumes from exactly
    where it left off (per Phase 5/6 orthogonality requirement).
    """

    def test_emergency_does_not_advance_fairness_counters(self):
        """
        When reason == EMERGENCY_PREEMPTION, update_priority_counters must NOT
        be called.  The scheduler's internal state should be identical before
        and after the emergency window.
        """
        scheduler = FairnessScheduler(max_consecutive_priority=2)
        manager = EmergencyManager()

        states = [
            _make_road_state(RoadId.ROAD_1, 2.0),
            _make_road_state(RoadId.ROAD_2, 1.5),
            _make_road_state(RoadId.ROAD_4, 0.5),
        ]

        # Normal cycle 1: Road 1 wins
        fairness_pick = scheduler.select_next_road(states, current_green=None)
        chosen, reason = manager.resolve_signal_decision(fairness_pick, [])
        assert reason == "NORMAL_PRIORITY"
        if reason == "NORMAL_PRIORITY":
            scheduler.update_priority_counters(states, chosen, 1.0)
        assert scheduler.consecutive_counts[RoadId.ROAD_1] == 1

        # Emergency on Road 4 arrives
        active_set = {10: _make_approaching_event(1, 10, RoadId.ROAD_4, 0.85)}

        # 5 emergency frames — counters must NOT change
        for t in range(2, 7):
            fairness_pick = scheduler.select_next_road(states, current_green=RoadId.ROAD_1)
            chosen, reason = manager.resolve_signal_decision(
                fairness_pick, list(active_set.values())
            )
            assert reason == "EMERGENCY_PREEMPTION"
            assert chosen == RoadId.ROAD_4
            # Gate: do NOT call update_priority_counters on emergency
            if reason == "NORMAL_PRIORITY":
                scheduler.update_priority_counters(states, chosen, float(t))

        # Counters frozen: Road 1 still at 1 (not advanced to 2 by emergency cycles)
        assert scheduler.consecutive_counts[RoadId.ROAD_1] == 1
        assert scheduler.consecutive_counts[RoadId.ROAD_2] == 0
        assert scheduler.consecutive_counts[RoadId.ROAD_4] == 0

    def test_fairness_resumes_correctly_after_emergency_clears(self):
        """
        Full cycle: fairness R1→R1(cap)→R2 interrupted by emergency on R4,
        then emergency clears and fairness resumes at R1 (cap skipped, R2 next).

        Timeline:
          t=1: Road 1 wins (count=1)
          t=2: Road 1 wins again (count=2, hitting cap next cycle)
          t=3..7: Emergency on Road 4 (5 frames, counters frozen at R1=2)
          t=8: Emergency clears. Road 1 is at cap → R2 wins. R1 resets.
          t=9: R2 was chosen at t=8. Road 1's count=0 (reset by switch-away).
               Road 1 should now be eligible again.
        """
        scheduler = FairnessScheduler(max_consecutive_priority=2)
        manager = EmergencyManager()
        active_set: dict = {}

        # Road 1 is always ranked first when no emergency
        base_states = [
            _make_road_state(RoadId.ROAD_1, 3.0),
            _make_road_state(RoadId.ROAD_2, 2.0),
            _make_road_state(RoadId.ROAD_3, 1.0),
            _make_road_state(RoadId.ROAD_4, 0.5),
        ]

        def fresh_states():
            # Return fresh RoadState objects (simulates Phase 3 always creating new)
            return [_make_road_state(r, s) for r, s in [
                (RoadId.ROAD_1, 3.0), (RoadId.ROAD_2, 2.0),
                (RoadId.ROAD_3, 1.0), (RoadId.ROAD_4, 0.5)
            ]]

        # t=1: Normal, Road 1 wins
        states = fresh_states()
        ranked = sorted(states, key=lambda s: s.road_load_score, reverse=True)
        fairness_pick = scheduler.select_next_road(ranked, current_green=None)
        chosen, reason = manager.resolve_signal_decision(fairness_pick, list(active_set.values()))
        assert reason == "NORMAL_PRIORITY"
        assert chosen == RoadId.ROAD_1
        scheduler.update_priority_counters(states, chosen, 1.0)
        assert scheduler.consecutive_counts[RoadId.ROAD_1] == 1

        # t=2: Normal, Road 1 wins again
        states = fresh_states()
        ranked = sorted(states, key=lambda s: s.road_load_score, reverse=True)
        fairness_pick = scheduler.select_next_road(ranked, current_green=RoadId.ROAD_1)
        chosen, reason = manager.resolve_signal_decision(fairness_pick, list(active_set.values()))
        assert reason == "NORMAL_PRIORITY"
        assert chosen == RoadId.ROAD_1
        scheduler.update_priority_counters(states, chosen, 2.0)
        assert scheduler.consecutive_counts[RoadId.ROAD_1] == 2

        # t=3..7: Emergency on Road 4 (5 frames)
        active_set[10] = _make_approaching_event(1, 10, RoadId.ROAD_4, 0.85)
        for t in range(3, 8):
            states = fresh_states()
            ranked = sorted(states, key=lambda s: s.road_load_score, reverse=True)
            fairness_pick = scheduler.select_next_road(ranked, current_green=RoadId.ROAD_1)
            chosen, reason = manager.resolve_signal_decision(fairness_pick, list(active_set.values()))
            assert reason == "EMERGENCY_PREEMPTION", f"t={t}: expected EMERGENCY_PREEMPTION"
            assert chosen == RoadId.ROAD_4
            # Gate: NOT updating fairness on emergency
            if reason == "NORMAL_PRIORITY":
                scheduler.update_priority_counters(states, chosen, float(t))

        # Counters still frozen exactly as they were before emergency
        assert scheduler.consecutive_counts[RoadId.ROAD_1] == 2
        assert scheduler.consecutive_counts[RoadId.ROAD_2] == 0

        # t=8: Emergency clears
        active_set.pop(10, None)

        states = fresh_states()
        ranked = sorted(states, key=lambda s: s.road_load_score, reverse=True)
        fairness_pick = scheduler.select_next_road(ranked, current_green=RoadId.ROAD_4)
        # Road 1 is at cap (count=2) → scheduler skips it and picks Road 2
        assert fairness_pick == RoadId.ROAD_2, (
            f"Expected Road 2 (Road 1 is at cap) but got {fairness_pick}"
        )
        chosen, reason = manager.resolve_signal_decision(fairness_pick, list(active_set.values()))
        assert reason == "NORMAL_PRIORITY"
        assert chosen == RoadId.ROAD_2
        scheduler.update_priority_counters(states, chosen, 8.0)

        # Choosing Road 2 resets Road 1 counter (switch-away rule)
        assert scheduler.consecutive_counts[RoadId.ROAD_1] == 0
        assert scheduler.consecutive_counts[RoadId.ROAD_2] == 1

        # t=9: Road 1 is eligible again (count=0), and is highest-ranked
        states = fresh_states()
        ranked = sorted(states, key=lambda s: s.road_load_score, reverse=True)
        fairness_pick = scheduler.select_next_road(ranked, current_green=RoadId.ROAD_2)
        assert fairness_pick == RoadId.ROAD_1
        chosen, reason = manager.resolve_signal_decision(fairness_pick, list(active_set.values()))
        assert reason == "NORMAL_PRIORITY"
        assert chosen == RoadId.ROAD_1

    def test_emergency_on_same_road_as_fairness_pick_still_frozen(self):
        """
        If the emergency happens to be on the SAME road the fairness scheduler
        would have picked anyway, EMERGENCY_PREEMPTION still fires.
        This guarantees the FSM gets the preemption flag (bypasses green_min_sec)
        and fairness counters are never advanced during an active emergency.
        """
        scheduler = FairnessScheduler(max_consecutive_priority=2)
        manager = EmergencyManager()

        states = [_make_road_state(RoadId.ROAD_1, 2.0), _make_road_state(RoadId.ROAD_2, 1.0)]

        # Emergency on ROAD_1 which is also the fairness pick
        active_set = {10: _make_approaching_event(1, 10, RoadId.ROAD_1, 0.85)}

        fairness_pick = scheduler.select_next_road(states, current_green=None)
        assert fairness_pick == RoadId.ROAD_1

        chosen, reason = manager.resolve_signal_decision(fairness_pick, list(active_set.values()))
        # EmergencyManager: valid emergency always returns EMERGENCY_PREEMPTION
        assert reason == "EMERGENCY_PREEMPTION"
        assert chosen == RoadId.ROAD_1
        # Fairness counters do NOT advance (reason is EMERGENCY_PREEMPTION)
        if reason == "NORMAL_PRIORITY":
            scheduler.update_priority_counters(states, chosen, 1.0)
        assert scheduler.consecutive_counts[RoadId.ROAD_1] == 0
