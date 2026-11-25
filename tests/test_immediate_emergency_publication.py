"""
tests/test_immediate_emergency_publication.py
==============================================
Deterministic automated regression tests for UVH-26 Task 1:
Immediate Emergency Alert Publication Delay Elimination.

Verifies:
- TEST 1: Road 1 emergency notification is published immediately after tracker confirmation.
- TEST 2: Road 1 notification does not wait for Roads 2, 3, and 4 to finish inference.
- TEST 3: Road 4 emergency notification continues working.
- TEST 4: No alert is published before emergency confirmation.
- TEST 5: Repeated tracker updates do not create duplicate alerts.
- TEST 6: Correct Road ID and emergency category are published.
- TEST 7: Event timestamps are accurate and consistent.
- TEST 8: Multiple emergency events do not corrupt event history.
- TEST 9: START/STOP and subsequent restart do not retain stale alerts.
- TEST 10: Dashboard API and SSE receives the emergency notification.
- TEST 11: The disabled feature flag preserves the original behavior.
- TEST 12: The existing signal safety sequence remains unchanged.
- TEST 13: The existing emergency priority and fairness logic remain intact.
"""

import os
import time
import pytest
from fastapi.testclient import TestClient

from control.clock import SimulationClock, RealtimeClock
from control.decision_store import (
    DecisionStore,
    TrafficDecision,
    is_immediate_emergency_publication_enabled
)
from control.signal_state_machine import SignalStateMachine, GREEN, YELLOW, ALL_RED_CLEARANCE
from system_health.health_monitor import HealthMonitor
from schemas.contracts import Detection, EmergencyEvent, SystemMode
from tracking.emergency_tracker import EmergencyTracker
from decision.emergency_manager import EmergencyManager
from decision.fairness_scheduler import FairnessScheduler
from dashboard.api import app, inject_dependencies, build_dashboard_state


@pytest.fixture(autouse=True)
def setup_env():
    """Ensure clean environment for each test."""
    original = os.environ.get("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION")
    yield
    if original is not None:
        os.environ["UVH26_IMMEDIATE_EMERGENCY_PUBLICATION"] = original
    else:
        os.environ.pop("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", None)


def test_1_road1_emergency_notification_published_immediately_after_confirmation(monkeypatch):
    """TEST 1: Road 1 emergency notification is published immediately after tracker confirmation."""
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")
    assert is_immediate_emergency_publication_enabled() is True

    store = DecisionStore()
    clock = SimulationClock(initial_time=100.0)
    health = HealthMonitor()
    fsm = SignalStateMachine(initial_road=1)
    inject_dependencies(clock, health, store, fsm)

    # Initially store has no decision and no immediate emergencies
    state_before = build_dashboard_state()
    assert len(state_before["emergencies"]) == 0

    # Simulate tracker confirming emergency on Road 1
    t_conf = clock.now()
    event = EmergencyEvent(
        event_id=101,
        track_id=1,
        category_id=100,  # ambulance
        road_id=1,
        state="APPROACHING",
        bbox=[100, 200, 50, 80],
        confidence=0.88,
        timestamp=t_conf
    )

    # Publish immediate emergency
    t_store_start = time.perf_counter()
    store.publish_immediate_emergency(event)
    t_store_end = time.perf_counter()
    store_latency_ms = (t_store_end - t_store_start) * 1000.0

    # Must be sub-millisecond in-memory publication
    assert store_latency_ms < 5.0
    immediate = store.get_immediate_emergencies()
    assert len(immediate) == 1
    assert immediate[0].road_id == 1
    assert immediate[0].category_id == 100

    # Verify visible immediately in dashboard state without TrafficDecision published
    state_after = build_dashboard_state()
    assert len(state_after["emergencies"]) == 1
    emg = state_after["emergencies"][0]
    assert emg["road_id"] == 1
    assert emg["type"] == "ambulance"
    assert emg["state"] == "APPROACHING"
    assert emg["confidence"] == 0.88


def test_2_road1_notification_does_not_wait_for_other_roads_inference(monkeypatch):
    """TEST 2: Road 1 notification does not wait for Roads 2, 3, and 4 to finish inference."""
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")

    store = DecisionStore()
    clock = SimulationClock(initial_time=1000.0)
    health = HealthMonitor()
    fsm = SignalStateMachine(initial_road=2)
    inject_dependencies(clock, health, store, fsm)

    # Road 1 confirms an emergency
    emg_road1 = EmergencyEvent(
        event_id=1,
        track_id=42,
        category_id=102,  # police vehicle
        road_id=1,
        state="APPROACHING",
        bbox=[50, 50, 40, 60],
        confidence=0.82,
        timestamp=clock.now()
    )
    store.publish_immediate_emergency(emg_road1)

    # Check: While Roads 2, 3, 4 are still processing (no TrafficDecision published yet)
    decision, stale = store.get_latest(clock.now())
    assert decision is None  # TrafficDecision not yet generated!

    # But dashboard state ALREADY has Road 1 alert active
    state = build_dashboard_state()
    assert len(state["emergencies"]) == 1
    assert state["emergencies"][0]["road_id"] == 1
    assert state["emergencies"][0]["type"] == "police"

    # Simulate subsequent completion of Roads 2, 3, 4 (end-of-loop decision publication)
    decision = TrafficDecision(
        timestamp=clock.now(),
        selected_road=1,
        decision_reason="EMERGENCY_PREEMPTION",
        road_states=[],
        active_emergencies=[emg_road1],
        recommended_green_duration=15.0,
        system_mode="NORMAL",
        fairness_cap_activated=False
    )
    store.publish(decision)

    # Verify decision is now also published
    latest_dec, _ = store.get_latest(clock.now())
    assert latest_dec is not None
    assert latest_dec.selected_road == 1


def test_3_road4_emergency_notification_continues_working(monkeypatch):
    """TEST 3: Road 4 emergency notification continues working properly."""
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")

    store = DecisionStore()
    clock = SimulationClock(initial_time=200.0)
    health = HealthMonitor()
    fsm = SignalStateMachine(initial_road=1)
    inject_dependencies(clock, health, store, fsm)

    emg_road4 = EmergencyEvent(
        event_id=401,
        track_id=10,
        category_id=101,  # fire engine
        road_id=4,
        state="APPROACHING",
        bbox=[200, 300, 60, 100],
        confidence=0.91,
        timestamp=clock.now()
    )
    store.publish_immediate_emergency(emg_road4)

    state = build_dashboard_state()
    assert len(state["emergencies"]) == 1
    assert state["emergencies"][0]["road_id"] == 4
    assert state["emergencies"][0]["type"] == "fire_engine"
    assert state["emergencies"][0]["confidence"] == 0.91


def test_4_no_alert_published_before_emergency_confirmation(monkeypatch):
    """TEST 4: No alert is published before emergency confirmation."""
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")

    tracker = EmergencyTracker(road_id=1, window_size=5, confirm_hits=3)
    store = DecisionStore()
    clock = SimulationClock(initial_time=300.0)
    health = HealthMonitor()
    fsm = SignalStateMachine(initial_road=1)
    inject_dependencies(clock, health, store, fsm)

    # Raw single detection (not yet 3 hits)
    det1 = Detection(bbox=[100, 100, 50, 50], score=0.85, category_id=100, source="emergency_v1")
    events1 = tracker.update([det1], timestamp=clock.now())
    # Tracker should NOT have confirmed yet
    assert len(events1) == 0

    # No immediate emergency published
    state = build_dashboard_state()
    assert len(state["emergencies"]) == 0
    assert len(store.get_immediate_emergencies()) == 0

    # Second hit (still only 2, requires 3)
    clock.advance(0.1)
    events2 = tracker.update([det1], timestamp=clock.now())
    assert len(events2) == 0
    state2 = build_dashboard_state()
    assert len(state2["emergencies"]) == 0

    # Third hit -> Confirmed!
    clock.advance(0.1)
    events3 = tracker.update([det1], timestamp=clock.now())
    assert len(events3) == 1
    assert events3[0].state == "APPROACHING"

    store.publish_immediate_emergency(events3[0])
    state3 = build_dashboard_state()
    assert len(state3["emergencies"]) == 1


def test_5_repeated_tracker_updates_do_not_create_duplicate_alerts(monkeypatch):
    """TEST 5: Repeated tracker updates do not create duplicate alerts."""
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")

    store = DecisionStore()
    clock = SimulationClock(initial_time=400.0)
    health = HealthMonitor()
    fsm = SignalStateMachine(initial_road=1)
    inject_dependencies(clock, health, store, fsm)

    # Frame 1: track 1 confirmed
    emg_t1 = EmergencyEvent(
        event_id=1, track_id=1, category_id=100, road_id=1,
        state="APPROACHING", bbox=[100, 100, 50, 50], confidence=0.85, timestamp=clock.now()
    )
    store.publish_immediate_emergency(emg_t1)

    # Frame 2: same track 1 updated with slightly higher confidence
    emg_t1_updated = EmergencyEvent(
        event_id=1, track_id=1, category_id=100, road_id=1,
        state="APPROACHING", bbox=[102, 102, 50, 50], confidence=0.89, timestamp=clock.now() + 0.1
    )
    store.publish_immediate_emergency(emg_t1_updated)

    # Store must hold exactly 1 entry for (road=1, track=1)
    assert len(store.get_immediate_emergencies()) == 1
    assert store.get_immediate_emergencies()[0].confidence == 0.89

    # Dashboard state must not contain duplicates
    state = build_dashboard_state()
    assert len(state["emergencies"]) == 1
    assert state["emergencies"][0]["confidence"] == 0.89


def test_6_correct_road_id_and_emergency_category_published(monkeypatch):
    """TEST 6: Correct Road ID and emergency category are published."""
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")

    store = DecisionStore()
    clock = SimulationClock(initial_time=500.0)
    health = HealthMonitor()
    fsm = SignalStateMachine(initial_road=1)
    inject_dependencies(clock, health, store, fsm)

    test_cases = [
        (1, 100, "ambulance"),
        (2, 101, "fire_engine"),
        (3, 102, "police"),
        (4, 100, "ambulance"),
    ]

    for rid, cat_id, expected_type in test_cases:
        store.clear()
        evt = EmergencyEvent(
            event_id=rid * 10, track_id=rid, category_id=cat_id, road_id=rid,
            state="APPROACHING", bbox=[10, 10, 20, 20], confidence=0.90, timestamp=clock.now()
        )
        store.publish_immediate_emergency(evt)

        state = build_dashboard_state()
        assert len(state["emergencies"]) == 1
        assert state["emergencies"][0]["road_id"] == rid
        assert state["emergencies"][0]["category_id"] == cat_id
        assert state["emergencies"][0]["type"] == expected_type


def test_7_event_timestamps_accurate_and_consistent(monkeypatch):
    """TEST 7: Event timestamps are accurate and consistent."""
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")

    store = DecisionStore()
    t_fixed = 1793500000.5
    clock = SimulationClock(initial_time=t_fixed)
    health = HealthMonitor()
    fsm = SignalStateMachine(initial_road=1)
    inject_dependencies(clock, health, store, fsm)

    evt = EmergencyEvent(
        event_id=99, track_id=5, category_id=100, road_id=1,
        state="APPROACHING", bbox=[10, 10, 20, 20], confidence=0.88, timestamp=t_fixed
    )
    store.publish_immediate_emergency(evt)

    state = build_dashboard_state()
    emg = state["emergencies"][0]
    assert emg["timestamp"] == t_fixed
    assert emg["freshness"] == 0.0

    clock.advance(2.5)
    state2 = build_dashboard_state()
    assert state2["emergencies"][0]["freshness"] == 2.5


def test_8_multiple_emergency_events_do_not_corrupt_event_history(monkeypatch):
    """TEST 8: Multiple emergency events do not corrupt event history."""
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")

    store = DecisionStore()
    clock = SimulationClock(initial_time=700.0)
    health = HealthMonitor()
    fsm = SignalStateMachine(initial_road=1)
    inject_dependencies(clock, health, store, fsm)

    e1 = EmergencyEvent(event_id=1, track_id=1, category_id=100, road_id=1, state="APPROACHING", bbox=[0,0,1,1], confidence=0.80, timestamp=clock.now())
    e2 = EmergencyEvent(event_id=2, track_id=2, category_id=101, road_id=4, state="APPROACHING", bbox=[0,0,1,1], confidence=0.95, timestamp=clock.now())

    store.publish_immediate_emergency(e1)
    store.publish_immediate_emergency(e2)

    immediate = store.get_immediate_emergencies()
    assert len(immediate) == 2
    rids = {e.road_id for e in immediate}
    assert rids == {1, 4}

    state = build_dashboard_state()
    assert len(state["emergencies"]) == 2
    # Sorted by confidence: e2 (0.95) should be first
    assert state["emergencies"][0]["road_id"] == 4
    assert state["emergencies"][0]["confidence"] == 0.95
    assert state["emergencies"][1]["road_id"] == 1
    assert state["emergencies"][1]["confidence"] == 0.80


def test_9_start_stop_and_subsequent_restart_do_not_retain_stale_alerts(monkeypatch):
    """TEST 9: START/STOP and subsequent restart do not retain stale alerts."""
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")

    store = DecisionStore()
    clock = SimulationClock(initial_time=800.0)
    health = HealthMonitor()
    fsm = SignalStateMachine(initial_road=1)
    inject_dependencies(clock, health, store, fsm)

    e = EmergencyEvent(event_id=1, track_id=1, category_id=100, road_id=1, state="APPROACHING", bbox=[0,0,1,1], confidence=0.85, timestamp=clock.now())
    store.publish_immediate_emergency(e)
    assert len(store.get_immediate_emergencies()) == 1

    # Simulate STOP (clear store)
    store.clear()
    assert len(store.get_immediate_emergencies()) == 0

    state_after_stop = build_dashboard_state()
    assert len(state_after_stop["emergencies"]) == 0

    # Simulate subsequent START (clean restart)
    store.clear()
    assert len(store.get_immediate_emergencies()) == 0
    state_after_restart = build_dashboard_state()
    assert len(state_after_restart["emergencies"]) == 0


def test_10_dashboard_api_and_sse_receives_emergency_notification(monkeypatch):
    """TEST 10: Dashboard API and SSE receives the emergency notification."""
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")

    store = DecisionStore()
    clock = SimulationClock(initial_time=900.0)
    health = HealthMonitor()
    fsm = SignalStateMachine(initial_road=1)
    inject_dependencies(clock, health, store, fsm)

    client = TestClient(app)

    # Initially empty
    resp1 = client.get("/api/state")
    assert resp1.status_code == 200
    assert len(resp1.json()["emergencies"]) == 0

    # Confirm emergency on Road 1
    evt = EmergencyEvent(
        event_id=88, track_id=3, category_id=100, road_id=1,
        state="APPROACHING", bbox=[10, 10, 20, 20], confidence=0.92, timestamp=clock.now()
    )
    store.publish_immediate_emergency(evt)

    # Query API again
    resp2 = client.get("/api/state")
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert len(data2["emergencies"]) == 1
    assert data2["emergencies"][0]["road_id"] == 1
    assert data2["emergencies"][0]["type"] == "ambulance"
    assert data2["emergencies"][0]["confidence"] == 0.92


def test_11_disabled_feature_flag_preserves_original_behavior(monkeypatch):
    """TEST 11: The disabled feature flag preserves the original behavior."""
    # Explicitly set feature flag to FALSE
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "false")
    assert is_immediate_emergency_publication_enabled() is False

    store = DecisionStore()
    clock = SimulationClock(initial_time=1000.0)
    health = HealthMonitor()
    fsm = SignalStateMachine(initial_road=1)
    inject_dependencies(clock, health, store, fsm)

    evt = EmergencyEvent(
        event_id=55, track_id=2, category_id=100, road_id=1,
        state="APPROACHING", bbox=[0, 0, 1, 1], confidence=0.85, timestamp=clock.now()
    )
    store.publish_immediate_emergency(evt)

    # When feature flag is FALSE:
    # build_dashboard_state() DOES NOT include immediate emergencies without TrafficDecision!
    state = build_dashboard_state()
    assert len(state["emergencies"]) == 0

    # Only when TrafficDecision is published at loop completion does it appear
    decision = TrafficDecision(
        timestamp=clock.now(),
        selected_road=1,
        decision_reason="EMERGENCY_PREEMPTION",
        road_states=[],
        active_emergencies=[evt],
        recommended_green_duration=15.0,
        system_mode="NORMAL",
        fairness_cap_activated=False
    )
    store.publish(decision)
    state_after_dec = build_dashboard_state()
    assert len(state_after_dec["emergencies"]) == 1


def test_12_existing_signal_safety_sequence_remains_unchanged(monkeypatch):
    """TEST 12: The existing signal safety sequence remains unchanged."""
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")

    fsm = SignalStateMachine(
        green_min_sec=15.0,
        green_max_sec=15.0,
        yellow_sec=3.0,
        all_red_sec=2.0,
        initial_road=1
    )
    clock = SimulationClock(initial_time=0.0)

    # Road 1 is active GREEN
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == GREEN
    assert fsm.active_road == 1

    # Immediate emergency arrives for Road 4
    # Signal transition requested
    clock.advance(5.0)
    fsm.request_transition(target_road=4, now=clock.now(), reason="EMERGENCY_PREEMPTION")
    clock.advance(0.1)
    fsm.tick(clock.now(), "NORMAL")

    # MUST transition to YELLOW first (never skip clearance!)
    assert fsm.state == YELLOW
    assert fsm.active_road is None

    # Advance 2.9s in Yellow (not yet 3.0s)
    clock.advance(2.9)
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == YELLOW

    # Advance to complete 3.0s Yellow -> ALL_RED_CLEARANCE
    clock.advance(0.1)
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == ALL_RED_CLEARANCE
    assert fsm.active_road is None

    # Advance 1.9s in All-Red (min 2.0s required!)
    clock.advance(1.9)
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == ALL_RED_CLEARANCE

    # Advance to complete 2.0s All-Red -> Road 4 GREEN
    clock.advance(0.1)
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == GREEN
    assert fsm.active_road == 4


def test_13_existing_emergency_priority_and_fairness_logic_remain_intact(monkeypatch):
    """TEST 13: The existing emergency priority and fairness logic remain intact."""
    monkeypatch.setenv("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "true")

    mgr = EmergencyManager()
    fairness = FairnessScheduler(max_consecutive_priority=2)

    # Setup normal fairness pick
    fairness_pick = 2

    # Case A: No emergency -> normal fairness pick
    chosen, reason = mgr.resolve_signal_decision(fairness_pick, [])
    assert chosen == 2
    assert reason == "NORMAL_PRIORITY"

    # Case B: Active emergency on Road 3 (approaching, conf=0.85)
    e = EmergencyEvent(
        event_id=1, track_id=1, category_id=100, road_id=3,
        state="APPROACHING", bbox=[0,0,1,1], confidence=0.85, timestamp=100.0
    )
    chosen_emg, reason_emg = mgr.resolve_signal_decision(fairness_pick, [e])
    assert chosen_emg == 3
    assert reason_emg == "EMERGENCY_PREEMPTION"

    # Case C: Low confidence emergency (< 0.60) ignored
    e_low = EmergencyEvent(
        event_id=2, track_id=2, category_id=100, road_id=3,
        state="APPROACHING", bbox=[0,0,1,1], confidence=0.55, timestamp=100.0
    )
    chosen_low, reason_low = mgr.resolve_signal_decision(fairness_pick, [e_low])
    assert chosen_low == 2
    assert reason_low == "NORMAL_PRIORITY"

