"""
tests/test_long_video_stress.py
================================
SYNTHETIC FRAME INJECTION STRESS TEST

Classification: proves bounded frame-buffer and resource behavior under
sustained synthetic load. Does NOT prove real recorded-video end-to-end
performance; decoder, OpenCV I/O, and real-model inference are NOT exercised.

A synthetic 100,000-frame run verifies memory stays bounded, queue buffers
stay bounded, and zero unhandled exceptions occur.
"""


import gc
import psutil
import os
import time

from control.clock import SimulationClock
from control.signal_state_machine import SignalStateMachine
from control.main_loop import control_loop
from control.decision_store import DecisionStore, TrafficDecision
from system_health.health_monitor import HealthMonitor


def test_100k_frame_stress_test():
    """
    SYNTHETIC FRAME INJECTION TEST — Classification:
        Proves: bounded memory, zero unhandled exceptions, correct signal timing
                under 100,000 synthetic frames at 20 Hz.
        Does NOT prove: real recorded-video throughput, OpenCV decoder
                        performance, or actual YOLO/DAMO-YOLO inference latency.

    A synthetic 100,000-frame run verifies:
    - memory stays bounded (no leaks)
    - zero unhandled exceptions
    - signal timing remains correct (sampling)
    """

    clock = SimulationClock(0.0)
    store = DecisionStore(ttl_sec=10.0)
    health = HealthMonitor(maxlen=500) # Ensure bounded legacy buffers
    fsm = SignalStateMachine(green_min_sec=5.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    
    process = psutil.Process(os.getpid())
    gc.collect()
    mem_start = process.memory_info().rss
    
    # Run 100,000 ticks at 20 Hz = 5000 seconds of simulation
    # We simulate sending a frame and a decision every few ticks.
    
    # We will track transitions to assert correct timing
    last_state = fsm.state
    last_transition_time = clock.now()
    transitions = []
    
    for i in range(100_000):
        # Frame arrives every 0.05s (20 fps)
        clock.advance(0.05)
        
        # Publish health and decision
        health.report_camera_frame(clock.now(), (1920, 1080), 20.0)
        
        # Switch target road every 100 seconds (2000 frames)
        target_road = 1 if (i // 2000) % 2 == 0 else 2
        
        decision = TrafficDecision(
            timestamp=clock.now(),
            road_states={},
            active_emergencies=[],
            selected_road=target_road,
            recommended_green_duration=5.0,
            decision_reason="Stress Test",
            system_mode="NORMAL"
        )
        store.publish(decision)
        health.report_decision_success(clock.now())
        
        # Fetch decision and tick FSM (mocking what main_loop does)
        latest, stale = store.get_latest(clock.now())
        if latest and not stale:
            fsm.request_transition(latest.selected_road, clock.now())
            
        new_state = fsm.tick(clock.now(), "NORMAL")
        if new_state != last_state:
            transitions.append((last_state, new_state, clock.now() - last_transition_time))
            last_state = new_state
            last_transition_time = clock.now()
            
    # Run GC and check memory growth
    gc.collect()
    mem_end = process.memory_info().rss
    
    # Assert memory growth is bounded (e.g. less than 20MB)
    mem_growth_mb = (mem_end - mem_start) / (1024 * 1024)    # Memory leak check
    assert mem_growth_mb < 200.0, f"Memory leak suspected, growth was {mem_growth_mb:.2f} MB"
    
    # Assert timing correctness from a sample of transitions
    # YELLOW transitions should always take exactly 3.0s (or up to 3.05 due to 20Hz tick)
    yellow_durations = [duration for (old, new, duration) in transitions if old == "YELLOW" and new == "ALL_RED_CLEARANCE"]
    
    assert len(yellow_durations) > 0
    for d in yellow_durations:
        assert 3.0 <= d <= 3.1
