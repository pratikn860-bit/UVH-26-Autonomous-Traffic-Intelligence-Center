"""
tests/test_emergency_road4_priority.py
======================================
Comprehensive tests for the emergency Road 4 priority fix.

Covers:
  1. Police/Ambulance/Fire Engine on Road 4 → road_id=4
  2. Emergency on Road 4 overrides currently-green Road 1/2/3
  3. Road 4 becomes NEXT GREEN after safe clearance
  4. Emergency does not consume fairness counter
  5. After emergency clearance, normal rotation resumes
  6. Same-road emergency returns EMERGENCY_PREEMPTION
  7. EmergencyTrack deterministic road_id at creation
  8. Full signal FSM integration: GREEN→YELLOW→ALL_RED→GREEN(road4)
"""

from __future__ import annotations

import pytest
from schemas.contracts import (
    RoadId, EmergencyEvent, RoadState, Detection,
    EMERGENCY_CATEGORY_MAPPING,
)
from decision.emergency_manager import EmergencyManager
from decision.fairness_scheduler import FairnessScheduler
from tracking.emergency_tracker import EmergencyTracker, EmergencyTrack
from control.signal_state_machine import (
    SignalStateMachine, GREEN, YELLOW, ALL_RED_CLEARANCE,
)
from configs.constants import MIN_EMERGENCY_CONFIDENCE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_detection(category_id: int, score: float = 0.80) -> Detection:
    """Create a Detection with the given category_id and score."""
    return Detection(
        bbox=[100.0, 100.0, 50.0, 50.0],
        category_id=category_id,
        score=score,
        source="emergency_v1",
        emergency=True,
    )


def _make_approaching_event(
    event_id: int,
    track_id: int,
    road_id: RoadId,
    category_id: int = 100,
    confidence: float = 0.80,
) -> EmergencyEvent:
    return EmergencyEvent(
        event_id=event_id,
        track_id=track_id,
        category_id=category_id,
        road_id=road_id,
        state="APPROACHING",
        bbox=[100.0, 100.0, 50.0, 50.0],
        confidence=confidence,
        timestamp=1.0,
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
# 1. Deterministic road_id for all emergency vehicle types on Road 4
# ---------------------------------------------------------------------------

class TestEmergencyRoad4RoadId:
    """
    EmergencyTracker for road_id=4 must produce EmergencyEvent.road_id=4
    for every emergency vehicle type: Ambulance (100), Fire Engine (101),
    Police (102).
    """

    def _confirm_tracker(self, tracker, category_id: int) -> EmergencyEvent:
        """Feed enough detections to trigger APPROACHING and return the event."""
        det = _make_detection(category_id, score=0.80)
        events = []
        # Feed 5 frames with the same detection to hit confirm_hits=3
        for i in range(5):
            result = tracker.update([det], timestamp=float(i))
            events.extend(result)
        # Find the APPROACHING event
        approaching = [e for e in events if e.state == "APPROACHING"]
        assert len(approaching) >= 1, (
            f"Expected APPROACHING event for cat_id={category_id}, got states: "
            f"{[e.state for e in events]}"
        )
        return approaching[0]

    def test_police_on_road4_produces_road_id_4(self):
        """Police (cat_id=102) detected on Road 4 → road_id=4."""
        tracker = EmergencyTracker(road_id=4)
        event = self._confirm_tracker(tracker, category_id=102)
        assert event.road_id == 4, f"Expected road_id=4, got {event.road_id}"
        assert event.category_id == 102

    def test_ambulance_on_road4_produces_road_id_4(self):
        """Ambulance (cat_id=100) detected on Road 4 → road_id=4."""
        tracker = EmergencyTracker(road_id=4)
        event = self._confirm_tracker(tracker, category_id=100)
        assert event.road_id == 4, f"Expected road_id=4, got {event.road_id}"
        assert event.category_id == 100

    def test_fire_engine_on_road4_produces_road_id_4(self):
        """Fire Engine (cat_id=101) detected on Road 4 → road_id=4."""
        tracker = EmergencyTracker(road_id=4)
        event = self._confirm_tracker(tracker, category_id=101)
        assert event.road_id == 4, f"Expected road_id=4, got {event.road_id}"
        assert event.category_id == 101

    def test_emergency_track_road_id_set_at_creation(self):
        """EmergencyTrack must have road_id=4 from init, never None."""
        det = _make_detection(102, score=0.80)
        track = EmergencyTrack(det, track_id=1, event_id=1, road_id=4)
        assert track.road_id == 4, f"Expected road_id=4 at creation, got {track.road_id}"

    def test_emergency_track_road_id_none_without_explicit_arg(self):
        """EmergencyTrack without road_id arg defaults to None (backward compat)."""
        det = _make_detection(100, score=0.80)
        track = EmergencyTrack(det, track_id=1, event_id=1)
        assert track.road_id is None


# ---------------------------------------------------------------------------
# 2. Emergency on Road 4 overrides currently-green Road 1/2/3
# ---------------------------------------------------------------------------

class TestEmergencyOverridesCurrentGreen:
    """
    Emergency on Road 4 must return EMERGENCY_PREEMPTION and choose Road 4,
    regardless of which road the fairness scheduler picks.
    """

    @pytest.mark.parametrize("fairness_road", [RoadId.ROAD_1, RoadId.ROAD_2, RoadId.ROAD_3])
    def test_emergency_road4_overrides_fairness_pick(self, fairness_road):
        """Emergency on Road 4 overrides fairness pick for Roads 1, 2, 3."""
        manager = EmergencyManager()
        active = [_make_approaching_event(1, 10, RoadId.ROAD_4, confidence=0.85)]
        chosen, reason = manager.resolve_signal_decision(fairness_road, active)
        assert reason == "EMERGENCY_PREEMPTION"
        assert chosen == RoadId.ROAD_4

    def test_emergency_road4_overrides_even_when_fairness_picks_road4(self):
        """
        Even if the fairness scheduler coincidentally picks Road 4, the result
        must be EMERGENCY_PREEMPTION (not NORMAL_PRIORITY) to ensure the FSM
        gets the preemption flag and fairness counters are frozen.
        """
        manager = EmergencyManager()
        active = [_make_approaching_event(1, 10, RoadId.ROAD_4, confidence=0.85)]
        chosen, reason = manager.resolve_signal_decision(RoadId.ROAD_4, active)
        assert reason == "EMERGENCY_PREEMPTION"
        assert chosen == RoadId.ROAD_4


# ---------------------------------------------------------------------------
# 3. Road 4 becomes NEXT GREEN after safe clearance (FSM integration)
# ---------------------------------------------------------------------------

class TestRoad4BecomesNextGreenAfterSafeClearance:
    """
    Full signal FSM integration test:
    Road 1 GREEN → emergency on Road 4 →
    YELLOW → ALL_RED_CLEARANCE → Road 4 GREEN.
    """

    def test_green_to_yellow_to_all_red_to_road4_green(self):
        """
        Simulate the full signal transition sequence when an emergency
        is detected on Road 4 while Road 1 is green.
        """
        fsm = SignalStateMachine(
            green_min_sec=15.0,
            yellow_sec=3.0,
            all_red_sec=2.0,
            initial_road=1,
        )
        now = 0.0

        # Road 1 is GREEN
        assert fsm.state == GREEN
        assert fsm.active_road == 1

        # Emergency on Road 4: request transition with EMERGENCY_PREEMPTION
        accepted = fsm.request_transition(4, now, reason="EMERGENCY_PREEMPTION")
        assert accepted is True

        # Tick — emergency preemption bypasses green_min_sec → YELLOW
        fsm.tick(now, "NORMAL")
        assert fsm.state == YELLOW, f"Expected YELLOW, got {fsm.state}"

        # Advance past yellow_sec (3.0s)
        now += 3.1
        fsm.tick(now, "NORMAL")
        assert fsm.state == ALL_RED_CLEARANCE, f"Expected ALL_RED_CLEARANCE, got {fsm.state}"

        # Advance past all_red_sec (2.0s)
        now += 2.1
        fsm.tick(now, "NORMAL")
        assert fsm.state == GREEN, f"Expected GREEN, got {fsm.state}"
        assert fsm.active_road == 4, f"Expected road 4, got {fsm.active_road}"

    def test_emergency_example_scenario(self):
        """
        Exact scenario from the requirements:
          Road 1 GREEN
          → emergency detected on Road 4
          → Road 1 YELLOW
          → ALL_RED_CLEARANCE
          → Road 4 GREEN
          → emergency handled
          → normal scheduling resumes
        """
        fsm = SignalStateMachine(
            green_min_sec=15.0,
            yellow_sec=3.0,
            all_red_sec=2.0,
            initial_road=1,
        )
        now = 0.0

        # Step 1: Road 1 GREEN
        assert fsm.state == GREEN
        assert fsm.active_road == 1

        # Step 2: Emergency detected on Road 4
        fsm.request_transition(4, now, reason="EMERGENCY_PREEMPTION")

        # Step 3: Road 1 → YELLOW
        fsm.tick(now, "NORMAL")
        assert fsm.state == YELLOW

        # Step 4: YELLOW → ALL_RED_CLEARANCE
        now += 3.5
        fsm.tick(now, "NORMAL")
        assert fsm.state == ALL_RED_CLEARANCE

        # Step 5: ALL_RED → Road 4 GREEN
        now += 2.5
        fsm.tick(now, "NORMAL")
        assert fsm.state == GREEN
        assert fsm.active_road == 4

        # Step 6: Emergency handled, normal scheduling resumes
        # Request transition to Road 2 (normal scheduling)
        now += 16.0  # Past green_min_sec
        fsm.request_transition(2, now, reason="NORMAL_PRIORITY")
        fsm.tick(now, "NORMAL")
        assert fsm.state == YELLOW

        now += 3.5
        fsm.tick(now, "NORMAL")
        assert fsm.state == ALL_RED_CLEARANCE

        now += 2.5
        fsm.tick(now, "NORMAL")
        assert fsm.state == GREEN
        assert fsm.active_road == 2  # Normal scheduling resumed


# ---------------------------------------------------------------------------
# 4. Emergency does not consume fairness counter
# ---------------------------------------------------------------------------

class TestEmergencyDoesNotConsumeFairness:
    """
    During EMERGENCY_PREEMPTION, update_priority_counters must NOT be called.
    Fairness counters must be frozen exactly as they were before the emergency.
    """

    def test_fairness_counters_frozen_during_emergency(self):
        scheduler = FairnessScheduler(max_consecutive_priority=2)
        manager = EmergencyManager()

        states = [
            _make_road_state(RoadId.ROAD_1, 3.0),
            _make_road_state(RoadId.ROAD_2, 2.0),
            _make_road_state(RoadId.ROAD_3, 1.0),
            _make_road_state(RoadId.ROAD_4, 0.5),
        ]

        # Normal cycle: Road 1 wins
        fairness_pick = scheduler.select_next_road(states, current_green=None)
        chosen, reason = manager.resolve_signal_decision(fairness_pick, [])
        assert reason == "NORMAL_PRIORITY"
        scheduler.update_priority_counters(states, chosen, 1.0)
        assert scheduler.consecutive_counts[RoadId.ROAD_1] == 1

        # Emergency on Road 4 — 10 frames
        active_emg = [_make_approaching_event(1, 10, RoadId.ROAD_4, confidence=0.85)]
        for t in range(2, 12):
            fairness_pick = scheduler.select_next_road(states, current_green=RoadId.ROAD_1)
            chosen, reason = manager.resolve_signal_decision(fairness_pick, active_emg)
            assert reason == "EMERGENCY_PREEMPTION"
            assert chosen == RoadId.ROAD_4
            # Gate: do NOT call update_priority_counters
            if reason == "NORMAL_PRIORITY":
                scheduler.update_priority_counters(states, chosen, float(t))

        # Counters unchanged from pre-emergency state
        assert scheduler.consecutive_counts[RoadId.ROAD_1] == 1
        assert scheduler.consecutive_counts[RoadId.ROAD_2] == 0
        assert scheduler.consecutive_counts[RoadId.ROAD_3] == 0
        assert scheduler.consecutive_counts[RoadId.ROAD_4] == 0


# ---------------------------------------------------------------------------
# 5. After emergency clearance, normal rotation resumes
# ---------------------------------------------------------------------------

class TestNormalRotationResumesAfterEmergency:
    """
    Once the emergency clears, fairness scheduling resumes from the exact
    frozen state — no counter reset, no skipped roads.
    """

    def test_fairness_resumes_from_frozen_state(self):
        scheduler = FairnessScheduler(max_consecutive_priority=2)
        manager = EmergencyManager()

        def fresh_states():
            return [
                _make_road_state(RoadId.ROAD_1, 3.0),
                _make_road_state(RoadId.ROAD_2, 2.0),
                _make_road_state(RoadId.ROAD_3, 1.0),
                _make_road_state(RoadId.ROAD_4, 0.5),
            ]

        # t=1: Normal, Road 1 wins (count=1)
        states = fresh_states()
        ranked = sorted(states, key=lambda s: s.road_load_score, reverse=True)
        pick = scheduler.select_next_road(ranked, current_green=None)
        chosen, reason = manager.resolve_signal_decision(pick, [])
        scheduler.update_priority_counters(states, chosen, 1.0)
        assert scheduler.consecutive_counts[RoadId.ROAD_1] == 1

        # t=2: Normal, Road 1 wins again (count=2)
        states = fresh_states()
        ranked = sorted(states, key=lambda s: s.road_load_score, reverse=True)
        pick = scheduler.select_next_road(ranked, current_green=RoadId.ROAD_1)
        chosen, reason = manager.resolve_signal_decision(pick, [])
        scheduler.update_priority_counters(states, chosen, 2.0)
        assert scheduler.consecutive_counts[RoadId.ROAD_1] == 2

        # t=3..7: Emergency on Road 4 (5 frames, counters frozen at R1=2)
        active_emg = [_make_approaching_event(1, 10, RoadId.ROAD_4, confidence=0.85)]
        for t in range(3, 8):
            states = fresh_states()
            ranked = sorted(states, key=lambda s: s.road_load_score, reverse=True)
            pick = scheduler.select_next_road(ranked, current_green=RoadId.ROAD_1)
            chosen, reason = manager.resolve_signal_decision(pick, active_emg)
            assert reason == "EMERGENCY_PREEMPTION"
            # NOT updating fairness

        # Counters still frozen
        assert scheduler.consecutive_counts[RoadId.ROAD_1] == 2

        # t=8: Emergency clears → Road 1 at cap → R2 wins
        states = fresh_states()
        ranked = sorted(states, key=lambda s: s.road_load_score, reverse=True)
        pick = scheduler.select_next_road(ranked, current_green=RoadId.ROAD_4)
        assert pick == RoadId.ROAD_2  # R1 at cap
        chosen, reason = manager.resolve_signal_decision(pick, [])
        assert reason == "NORMAL_PRIORITY"
        assert chosen == RoadId.ROAD_2
        scheduler.update_priority_counters(states, chosen, 8.0)

        # R1 reset by switch-away, R2 at 1
        assert scheduler.consecutive_counts[RoadId.ROAD_1] == 0
        assert scheduler.consecutive_counts[RoadId.ROAD_2] == 1

        # t=9: R1 eligible again
        states = fresh_states()
        ranked = sorted(states, key=lambda s: s.road_load_score, reverse=True)
        pick = scheduler.select_next_road(ranked, current_green=RoadId.ROAD_2)
        assert pick == RoadId.ROAD_1


# ---------------------------------------------------------------------------
# 6. Emergency confidence threshold preserved at 0.6
# ---------------------------------------------------------------------------

class TestEmergencyConfidenceThreshold:
    """Verify MIN_EMERGENCY_CONFIDENCE is exactly 0.6."""

    def test_threshold_is_0_6(self):
        assert MIN_EMERGENCY_CONFIDENCE == 0.6

    def test_below_threshold_ignored(self):
        manager = EmergencyManager()
        event = _make_approaching_event(1, 10, RoadId.ROAD_4, confidence=0.59)
        chosen, reason = manager.resolve_signal_decision(RoadId.ROAD_1, [event])
        assert reason == "NORMAL_PRIORITY"

    def test_at_threshold_accepted(self):
        manager = EmergencyManager()
        event = _make_approaching_event(1, 10, RoadId.ROAD_4, confidence=0.60)
        chosen, reason = manager.resolve_signal_decision(RoadId.ROAD_1, [event])
        assert reason == "EMERGENCY_PREEMPTION"
        assert chosen == RoadId.ROAD_4


# ---------------------------------------------------------------------------
# 7. Vehicle type logging uses EMERGENCY_CATEGORY_MAPPING
# ---------------------------------------------------------------------------

class TestEmergencyCategoryMapping:
    """Verify the EMERGENCY_CATEGORY_MAPPING is correctly defined."""

    def test_ambulance_mapping(self):
        assert EMERGENCY_CATEGORY_MAPPING[100] == "ambulance"

    def test_fire_engine_mapping(self):
        assert EMERGENCY_CATEGORY_MAPPING[101] == "fire_engine"

    def test_police_mapping(self):
        assert EMERGENCY_CATEGORY_MAPPING[102] == "police"


# ---------------------------------------------------------------------------
# 8. Full end-to-end: emergency + fairness + FSM integration
# ---------------------------------------------------------------------------

class TestEndToEndEmergencyPriority:
    """
    Full integration: EmergencyManager + FairnessScheduler + SignalStateMachine.
    Emergency detected on Road 4 while Road 1 is green → Road 4 becomes GREEN.
    """

    def test_full_pipeline_road4_emergency(self):
        """
        Simulate the full decision pipeline:
        1. Fairness picks Road 1
        2. Emergency on Road 4 overrides
        3. FSM transitions GREEN→YELLOW→ALL_RED→GREEN(Road 4)
        4. Emergency clears
        5. Normal fairness resumes
        """
        scheduler = FairnessScheduler(max_consecutive_priority=2)
        manager = EmergencyManager()
        fsm = SignalStateMachine(
            green_min_sec=15.0,
            yellow_sec=3.0,
            all_red_sec=2.0,
            initial_road=1,
        )
        now = 0.0

        states = [
            _make_road_state(RoadId.ROAD_1, 3.0),
            _make_road_state(RoadId.ROAD_2, 2.0),
            _make_road_state(RoadId.ROAD_3, 1.0),
            _make_road_state(RoadId.ROAD_4, 0.5),
        ]

        # Phase 1: Normal — Road 1 GREEN
        assert fsm.state == GREEN
        assert fsm.active_road == 1
        fairness_pick = scheduler.select_next_road(states, current_green=RoadId.ROAD_1)
        chosen, reason = manager.resolve_signal_decision(fairness_pick, [])
        assert reason == "NORMAL_PRIORITY"
        scheduler.update_priority_counters(states, chosen, now)

        # Phase 2: Emergency on Road 4
        active_emg = [_make_approaching_event(1, 10, RoadId.ROAD_4, category_id=102, confidence=0.85)]
        fairness_pick = scheduler.select_next_road(states, current_green=RoadId.ROAD_1)
        chosen, reason = manager.resolve_signal_decision(fairness_pick, active_emg)
        assert reason == "EMERGENCY_PREEMPTION"
        assert chosen == RoadId.ROAD_4

        # Apply to FSM
        fsm.request_transition(chosen, now, reason="EMERGENCY_PREEMPTION")
        fsm.tick(now, "NORMAL")
        assert fsm.state == YELLOW

        # Phase 3: YELLOW → ALL_RED
        now += 3.5
        fsm.tick(now, "NORMAL")
        assert fsm.state == ALL_RED_CLEARANCE

        # Phase 4: ALL_RED → Road 4 GREEN
        now += 2.5
        fsm.tick(now, "NORMAL")
        assert fsm.state == GREEN
        assert fsm.active_road == 4

        # Phase 5: Emergency clears
        # Normal fairness picks → Road 1 (still highest score, counter was at 1)
        now += 16.0
        fairness_pick = scheduler.select_next_road(states, current_green=RoadId.ROAD_4)
        chosen, reason = manager.resolve_signal_decision(fairness_pick, [])
        assert reason == "NORMAL_PRIORITY"
        # Normal scheduling has resumed
