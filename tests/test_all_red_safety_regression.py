import pytest
from control.clock import SimulationClock
from control.signal_state_machine import (
    SignalStateMachine,
    GREEN,
    YELLOW,
    ALL_RED_CLEARANCE,
    FLASHING_RED_FAILSAFE
)

def test_1_normal_road_to_road_transition_all_red_duration():
    """Verify normal road-to-road transition strictly maintains >= 2.0s All-Red."""
    clock = SimulationClock(initial_time=1000.0)
    fsm = SignalStateMachine(
        green_min_sec=15.0,
        green_max_sec=15.0,
        yellow_sec=3.0,
        all_red_sec=2.0,
        initial_road=1
    )
    # Start in GREEN
    assert fsm.state == GREEN
    assert fsm.active_road == 1
    
    # Request switch to Road 2
    fsm.request_transition(2, clock.now(), reason="NORMAL_TRAFFIC")
    
    # Advance to min green
    clock.advance(15.0)
    assert fsm.tick(clock.now(), "NORMAL") == YELLOW
    
    # Advance through Yellow (3.0s)
    clock.advance(3.0)
    assert fsm.tick(clock.now(), "NORMAL") == ALL_RED_CLEARANCE
    all_red_start = clock.now()
    
    # Verify at any time t < 2.0s, FSM remains in ALL_RED_CLEARANCE
    for step in [0.1, 0.5, 1.0, 1.5, 1.847, 1.999]:
        clock.set(all_red_start + step)
        assert fsm.tick(clock.now(), "NORMAL") == ALL_RED_CLEARANCE, f"Early transition at {step}s!"
        assert fsm.active_road is None
        
    # At exactly 2.0s, transition to GREEN is allowed
    clock.set(all_red_start + 2.0)
    assert fsm.tick(clock.now(), "NORMAL") == GREEN
    assert fsm.active_road == 2
    assert (clock.now() - all_red_start) >= 2.0

def test_2_emergency_preemption_during_green_all_red_duration():
    """Verify emergency preemption during GREEN strictly maintains >= 2.0s All-Red."""
    clock = SimulationClock(initial_time=1000.0)
    fsm = SignalStateMachine(
        green_min_sec=15.0,
        green_max_sec=15.0,
        yellow_sec=3.0,
        all_red_sec=2.0,
        initial_road=1
    )
    # 2 seconds into Green, emergency arrives on Road 4
    clock.advance(2.0)
    fsm.request_transition(4, clock.now(), reason="EMERGENCY_PREEMPTION")
    
    # Preemption overrides min green immediately to YELLOW
    assert fsm.tick(clock.now(), "EMERGENCY") == YELLOW
    yellow_start = clock.now()
    
    # Yellow must be served for full 3.0s
    clock.set(yellow_start + 2.999)
    assert fsm.tick(clock.now(), "EMERGENCY") == YELLOW
    
    clock.set(yellow_start + 3.0)
    assert fsm.tick(clock.now(), "EMERGENCY") == ALL_RED_CLEARANCE
    all_red_start = clock.now()
    
    # All-Red must NOT be shortened for emergency
    for t in [0.5, 1.0, 1.7148, 1.847, 1.999]:
        clock.set(all_red_start + t)
        assert fsm.tick(clock.now(), "EMERGENCY") == ALL_RED_CLEARANCE, f"All-Red truncated at {t}s!"
        
    clock.set(all_red_start + 2.0)
    assert fsm.tick(clock.now(), "EMERGENCY") == GREEN
    assert fsm.active_road == 4
    assert (clock.now() - all_red_start) >= 2.0

def test_3_emergency_preemption_during_yellow_all_red_duration():
    """Verify emergency preemption arriving during YELLOW does not truncate All-Red."""
    clock = SimulationClock(initial_time=1000.0)
    fsm = SignalStateMachine(yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    
    # Trigger normal yellow toward Road 2
    fsm.request_transition(2, clock.now(), reason="NORMAL_TRAFFIC")
    clock.advance(15.0)
    assert fsm.tick(clock.now(), "NORMAL") == YELLOW
    yellow_start = clock.now()
    
    # 1 second into Yellow, emergency preemption arrives for Road 4
    clock.set(yellow_start + 1.0)
    accepted = fsm.request_transition(4, clock.now(), reason="EMERGENCY_PREEMPTION")
    assert accepted is True
    
    # Remainder of Yellow served
    clock.set(yellow_start + 3.0)
    assert fsm.tick(clock.now(), "EMERGENCY") == ALL_RED_CLEARANCE
    all_red_start = clock.now()
    
    # Verify All-Red is not truncated
    clock.set(all_red_start + 1.847)
    assert fsm.tick(clock.now(), "EMERGENCY") == ALL_RED_CLEARANCE
    
    clock.set(all_red_start + 2.0)
    assert fsm.tick(clock.now(), "EMERGENCY") == GREEN
    assert fsm.active_road == 4
    assert (clock.now() - all_red_start) >= 2.0

def test_4_emergency_preemption_during_all_red_all_red_duration():
    """Verify emergency preemption arriving during ALL_RED is ignored/safe and cannot shorten clearance."""
    clock = SimulationClock(initial_time=1000.0)
    fsm = SignalStateMachine(yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    
    fsm.request_transition(2, clock.now(), reason="NORMAL_TRAFFIC")
    clock.advance(15.0)
    fsm.tick(clock.now(), "NORMAL")
    clock.advance(3.0)
    assert fsm.tick(clock.now(), "NORMAL") == ALL_RED_CLEARANCE
    all_red_start = clock.now()
    
    # Preemption request arriving during ALL_RED
    clock.set(all_red_start + 0.5)
    ignored = fsm.request_transition(4, clock.now(), reason="EMERGENCY_PREEMPTION")
    assert ignored is False  # Ignored during ALL_RED per FSM safety specification
    
    # Must complete full 2.0s
    clock.set(all_red_start + 1.847)
    assert fsm.tick(clock.now(), "EMERGENCY") == ALL_RED_CLEARANCE
    
    clock.set(all_red_start + 2.0)
    assert fsm.tick(clock.now(), "EMERGENCY") == GREEN
    assert (clock.now() - all_red_start) >= 2.0

def test_5_repeated_emergency_requests_during_all_red():
    """Verify rapid repeated emergency requests during ALL_RED cannot corrupt timers."""
    clock = SimulationClock(initial_time=1000.0)
    fsm = SignalStateMachine(yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    
    fsm.request_transition(2, clock.now(), reason="NORMAL")
    clock.advance(15.0)
    fsm.tick(clock.now(), "NORMAL")
    clock.advance(3.0)
    assert fsm.tick(clock.now(), "NORMAL") == ALL_RED_CLEARANCE
    all_red_start = clock.now()
    
    # Bombard with requests
    for t in [0.1, 0.2, 0.5, 0.8, 1.2, 1.5, 1.8, 1.99]:
        clock.set(all_red_start + t)
        fsm.request_transition(4, clock.now(), reason="EMERGENCY_PREEMPTION")
        assert fsm.tick(clock.now(), "EMERGENCY") == ALL_RED_CLEARANCE
        
    clock.set(all_red_start + 2.0)
    assert fsm.tick(clock.now(), "EMERGENCY") == GREEN
    assert (clock.now() - all_red_start) >= 2.0

def test_6_emergency_clearance_and_return_to_normal_operation():
    """Verify signal safety clearance when transitioning from emergency GREEN back to normal."""
    clock = SimulationClock(initial_time=1000.0)
    fsm = SignalStateMachine(
        green_min_sec=15.0,
        green_max_sec=15.0,
        emergency_max_sec=30.0,
        yellow_sec=3.0,
        all_red_sec=2.0,
        initial_road=4
    )
    # Put FSM in emergency GREEN
    fsm._current_phase_is_emergency = True
    assert fsm.state == GREEN
    assert fsm.active_road == 4
    
    # Emergency cleared, normal traffic requests Road 1
    clock.advance(5.0)
    fsm.request_transition(1, clock.now(), reason="NORMAL_PRIORITY")
    
    # Normal request cannot preempt emergency before min/max or emergency clearance
    clock.advance(10.0)  # total 15s
    assert fsm.tick(clock.now(), "NORMAL") == YELLOW
    yellow_start = clock.now()
    
    clock.set(yellow_start + 3.0)
    assert fsm.tick(clock.now(), "NORMAL") == ALL_RED_CLEARANCE
    all_red_start = clock.now()
    
    clock.set(all_red_start + 1.847)
    assert fsm.tick(clock.now(), "NORMAL") == ALL_RED_CLEARANCE
    
    clock.set(all_red_start + 2.0)
    assert fsm.tick(clock.now(), "NORMAL") == GREEN
    assert fsm.active_road == 1
    assert (clock.now() - all_red_start) >= 2.0

def test_7_multiple_consecutive_signal_transitions_all_red_integrity():
    """Verify 10 consecutive signal transitions strictly enforce all_red >= 2.0s on every cycle."""
    clock = SimulationClock(initial_time=1000.0)
    fsm = SignalStateMachine(green_min_sec=15.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    
    roads = [2, 3, 4, 1, 3, 2, 4, 1, 2, 4]
    for target in roads:
        fsm.request_transition(target, clock.now(), reason="CYCLE_TEST")
        clock.advance(15.0)
        assert fsm.tick(clock.now(), "NORMAL") == YELLOW
        clock.advance(3.0)
        assert fsm.tick(clock.now(), "NORMAL") == ALL_RED_CLEARANCE
        all_red_start = clock.now()
        
        # Verify interval < 2.0s is never permitted
        clock.advance(1.847)
        assert fsm.tick(clock.now(), "NORMAL") == ALL_RED_CLEARANCE
        
        # Advance remainder to 2.0s
        clock.advance(2.0 - 1.847)
        assert fsm.tick(clock.now(), "NORMAL") == GREEN
        assert fsm.active_road == target
        assert (clock.now() - all_red_start) >= 2.0

