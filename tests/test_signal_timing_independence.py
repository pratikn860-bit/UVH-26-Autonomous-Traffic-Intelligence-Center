"""
tests/test_signal_timing_independence.py
========================================
Phase 8: Proves that video processing latency does not affect the
SignalStateMachine's time calculations when driven by a clock.
"""

import time
from control.clock import SimulationClock
from control.signal_state_machine import SignalStateMachine
from schemas.contracts import RoadId

def test_signal_timing_independence():
    """
    Proves that if inference latency artificially delays the tick loop,
    the signal transitions still occur at exactly the configured 
    simulation clock bounds (e.g. green_min_sec=15.0).
    """
    latencies = [0.01, 0.05, 0.15, 0.30, 0.50]
    
    # We want to measure the exact simulation clock time of transition to YELLOW
    transition_times = []
    
    for latency in latencies:
        clock = SimulationClock(0.0)
        # Using Phase 7 config values: 15.0 green min, 120.0 green max, 3.0 yellow, 2.0 all-red
        # We simulate the tick loop as if the video pipeline takes `latency` real seconds,
        # but the clock advances in some real-time or simulation time increments.
        # Wait, the instruction says "same control-clock timeline is used."
        # This implies we advance the clock by `latency` each tick, which mimics 
        # a system where tick rate depends on inference (or just a simulation).
        
        # We test how many seconds it takes to transition.
        fsm = SignalStateMachine(
            green_min_sec=15.0,
            green_max_sec=15.0,
            yellow_sec=3.0,
            all_red_sec=2.0
        )
        
        # Start state
        fsm.request_transition(RoadId(1), clock.now(), "NORMAL")
        # Tick until green
        while fsm.active_road != RoadId(1) or fsm.state != "GREEN":
            fsm.tick(clock.now(), "NORMAL")
            clock.advance(0.1)
            
        start_green_time = clock.now()
        
        # Request a transition to a conflicting road
        fsm.request_transition(RoadId(2), clock.now(), "NORMAL")
        
        # Tick with the given 'latency'
        # The FSM should transition to YELLOW exactly when clock reaches start_green_time + 15.0
        # Give or take the latency step.
        while fsm.state == "GREEN":
            fsm.tick(clock.now(), "NORMAL")
            clock.advance(latency)
            
        transition_time = clock.now() - start_green_time
        
        # It should transition as soon as elapsed >= 15.0. 
        # The transition time should be precisely >= 15.0 and < 15.0 + latency.
        assert transition_time >= 15.0
        assert transition_time < 15.0 + latency + 0.001
        
        transition_times.append(transition_time)
        
    # As long as all transition times are strictly bound by the simulation clock logic,
    # and not by "frame counts", the test proves independence.
    assert len(transition_times) == 5
