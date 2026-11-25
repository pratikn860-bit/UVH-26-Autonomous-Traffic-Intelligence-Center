"""
tests/test_signal_state_machine_flows.py
========================================
Proves the safety invariants and logical flows of the Phase 7R FSM.
"""

import pytest
from control.signal_state_machine import SignalStateMachine, GREEN, YELLOW, ALL_RED_CLEARANCE, FLASHING_RED_FAILSAFE
from control.clock import SimulationClock

def test_initial_state():
    fsm = SignalStateMachine(initial_road=1)
    assert fsm.state == GREEN
    assert fsm.active_road == 1

def test_normal_road1_to_road2_transition():
    clock = SimulationClock()
    fsm = SignalStateMachine(green_min_sec=10.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    
    # 1. Start at Road 1 Green, wait 14s (within 15s max)
    clock.advance(14.0)
    assert fsm.tick(clock.now(), "NORMAL") == GREEN
    
    # 2. Receive decision for Road 2
    assert fsm.request_transition(2, clock.now(), "NORMAL_PRIORITY")
    
    # 3. Next tick -> transitions to YELLOW
    clock.advance(0.1)
    assert fsm.tick(clock.now(), "NORMAL") == YELLOW
    assert fsm.active_road is None
    
    # 4. Stay in Yellow until YELLOW_SEC elapsed (3.0)
    clock.advance(3.0)
    assert fsm.tick(clock.now(), "NORMAL") == ALL_RED_CLEARANCE
    
    # 5. Reach ALL_RED_CLEARANCE_SEC (2.0) -> transitions to GREEN for Road 2
    clock.advance(2.0)
    assert fsm.tick(clock.now(), "NORMAL") == GREEN
    assert fsm.active_road == 2

def test_repeated_same_road_decision():
    clock = SimulationClock()
    fsm = SignalStateMachine(green_min_sec=15.0, green_max_sec=15.0, initial_road=1)
    
    # Repeated requests for Road 1 shouldn't do anything because we're already there.
    # Wait, request_transition for the SAME road just sets next_road=1.
    for i in range(10):
        clock.advance(1.0)
        fsm.request_transition(1, clock.now(), "NORMAL_PRIORITY")
        assert fsm.tick(clock.now(), "NORMAL") == GREEN
        assert fsm.active_road == 1
        
    # Except if it exceeds green_max_sec (15.0) and there is a DIFFERENT request.
    # But if there's no different request, it just stays green.
    assert fsm.tick(clock.now(), "NORMAL") == GREEN

def test_max_green_termination():
    clock = SimulationClock()
    fsm = SignalStateMachine(green_min_sec=15.0, green_max_sec=15.0, initial_road=1)
    
    # 1. Start at GREEN, wait 14.9s (just before max green)
    clock.advance(14.9)
    assert fsm.tick(clock.now(), "NORMAL") == GREEN
    
    # 2. Reach max green (15.0s)
    # The FSM must now force a transition to enforce MAX_SERVICE_TIME,
    # even without a decision.
    clock.advance(0.1)
    assert fsm.tick(clock.now(), "NORMAL") == YELLOW

def test_stale_decision_degraded_mode():
    clock = SimulationClock()
    fsm = SignalStateMachine(green_min_sec=10.0, initial_road=1)
    clock.advance(14.0)
    
    # At 14.0, a decision for Road 2 arrives
    fsm.request_transition(2, clock.now(), "NORMAL_PRIORITY")
    clock.advance(0.1)
    assert fsm.tick(clock.now(), "NORMAL") == YELLOW
    
    # System goes DEGRADED (no new decisions arrive)
    # The FSM should just continue its committed transition to Road 2
    clock.advance(3.0)
    assert fsm.tick(clock.now(), "DEGRADED") == ALL_RED_CLEARANCE
    
    clock.advance(2.0)
    assert fsm.tick(clock.now(), "DEGRADED") == GREEN
    assert fsm.active_road == 2

def test_offline_failsafe():
    clock = SimulationClock()
    fsm = SignalStateMachine(green_min_sec=15.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    clock.advance(1.0)
    
    # System goes OFFLINE at 1.0s
    state = fsm.tick(clock.now(), "OFFLINE")
    # Must immediately terminate green (bypass min green)
    assert state == YELLOW
    
    clock.advance(3.0)
    assert fsm.tick(clock.now(), "OFFLINE") == ALL_RED_CLEARANCE
    
    # Next step must be FLASHING_RED_FAILSAFE
    clock.advance(2.0)
    assert fsm.tick(clock.now(), "OFFLINE") == FLASHING_RED_FAILSAFE
    assert fsm.active_road is None

def test_safety_invariant_never_bypass_clearance():
    clock = SimulationClock()
    fsm = SignalStateMachine(green_min_sec=10.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    clock.advance(14.0)
    
    # Request Road 2
    fsm.request_transition(2, clock.now(), "NORMAL")
    clock.advance(0.1)
    assert fsm.tick(clock.now(), "NORMAL") == YELLOW
    
    # Erratically request Road 3 while in YELLOW. 
    # State machine should register Road 3 as next target, but NOT skip clearance.
    fsm.request_transition(3, clock.now(), "NORMAL")
    clock.advance(1.0)
    assert fsm.tick(clock.now(), "NORMAL") == YELLOW
    
    clock.advance(2.0)
    assert fsm.tick(clock.now(), "NORMAL") == ALL_RED_CLEARANCE
    
    clock.advance(2.0)
    assert fsm.tick(clock.now(), "NORMAL") == GREEN
    assert fsm.active_road == 3

def test_yellow_duration_is_exactly_configured():
    clock = SimulationClock()
    fsm = SignalStateMachine(green_min_sec=10.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    clock.advance(14.0)
    
    fsm.request_transition(2, clock.now(), "NORMAL")
    clock.advance(0.1)
    assert fsm.tick(clock.now(), "NORMAL") == YELLOW
    
    clock.advance(2.8) # 2.9 total elapsed
    assert fsm.tick(clock.now(), "NORMAL") == YELLOW
    
    clock.advance(0.2) # 3.1 total elapsed
    assert fsm.tick(clock.now(), "NORMAL") == ALL_RED_CLEARANCE

def test_all_red_duration_is_exactly_configured():
    clock = SimulationClock()
    fsm = SignalStateMachine(green_min_sec=10.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    clock.advance(14.0)
    
    fsm.request_transition(2, clock.now(), "NORMAL")
    clock.advance(0.1)
    fsm.tick(clock.now(), "NORMAL")
    clock.advance(3.0)
    assert fsm.tick(clock.now(), "NORMAL") == ALL_RED_CLEARANCE
    
    clock.advance(1.8) # 1.8 elapsed
    assert fsm.tick(clock.now(), "NORMAL") == ALL_RED_CLEARANCE
    
    clock.advance(0.3) # 2.1 elapsed
    assert fsm.tick(clock.now(), "NORMAL") == GREEN
