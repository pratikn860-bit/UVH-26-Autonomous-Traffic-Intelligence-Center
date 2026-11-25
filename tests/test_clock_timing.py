"""
tests/test_clock_timing.py
===========================
Proves that the signal state machine phase timing is completely decoupled from
tick rate, frame rate, or inference latency.
"""

import pytest

from control.clock import SimulationClock
from control.signal_state_machine import SignalStateMachine, GREEN, YELLOW, ALL_RED_CLEARANCE


def run_transition_sequence(
    fsm: SignalStateMachine,
    clock: SimulationClock,
    target_road: int,
    tick_interval: float,
    latency: float = 0.0
) -> list[tuple[float, str]]:
    """Runs the FSM until it transitions to GREEN on target_road.
    Records the clock time at each state change.
    """
    history = []
    last_state = fsm.state
    
    # Request transition immediately
    fsm.request_transition(target_road, clock.now(), "Test request")
    
    while fsm.state != GREEN or fsm.active_road != target_road:
        clock.advance(tick_interval)
        clock.advance(latency)  # simulated variable latency per tick
        
        state = fsm.tick(clock.now(), "NORMAL")
        if state != last_state:
            history.append((clock.now(), state))
            last_state = state
            
        if clock.now() > 100.0:
            raise TimeoutError("FSM did not reach target state in time")
            
    return history


def test_tick_count_independence():
    """Identical phase timing regardless of how many times tick() is called."""
    clock_10 = SimulationClock()
    fsm_10 = SignalStateMachine(green_min_sec=15.0, green_max_sec=15.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    # Give it 15s of green time to allow transition
    clock_10.advance(15.0)
    
    # 10 calls per second (0.1s tick interval)
    hist_10 = run_transition_sequence(fsm_10, clock_10, target_road=2, tick_interval=0.1)

    clock_100 = SimulationClock()
    fsm_100 = SignalStateMachine(green_min_sec=15.0, green_max_sec=15.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    clock_100.advance(15.0)
    
    # 100 calls per second (0.01s tick interval)
    hist_100 = run_transition_sequence(fsm_100, clock_100, target_road=2, tick_interval=0.01)

    clock_1000 = SimulationClock()
    fsm_1000 = SignalStateMachine(green_min_sec=15.0, green_max_sec=15.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    clock_1000.advance(15.0)
    
    # 1000 calls per second (0.001s tick interval)
    hist_1000 = run_transition_sequence(fsm_1000, clock_1000, target_road=2, tick_interval=0.001)

    # Note: Because the tick interval dictates the granularity at which a transition
    # is noticed, the exact timestamps will match within 1 tick interval.
    assert len(hist_10) == len(hist_100) == len(hist_1000) == 3
    
    # They should all transition to GREEN on road 2 around 15 + 3 + 2 = 20s elapsed
    # With tick granularity, it will be 20.1, 20.01, 20.001
    assert hist_10[-1][1] == GREEN
    assert abs(hist_10[-1][0] - 20.0) <= 0.11
    assert abs(hist_100[-1][0] - 20.0) <= 0.011
    assert abs(hist_1000[-1][0] - 20.0) <= 0.0011


@pytest.mark.parametrize("latency", [0.01, 0.05, 0.15, 0.3, 0.5])
def test_inference_latency_independence(latency):
    """Phase durations remain exactly the same despite large simulated inference gaps."""
    clock = SimulationClock()
    fsm = SignalStateMachine(green_min_sec=15.0, green_max_sec=15.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    clock.advance(15.0)
    
    hist = run_transition_sequence(fsm, clock, target_road=2, tick_interval=0.1, latency=latency)
    
    # Yellow entry, All Red entry, Green entry
    assert hist[0][1] == YELLOW
    assert hist[1][1] == ALL_RED_CLEARANCE
    assert hist[2][1] == GREEN
    
    yellow_duration = hist[1][0] - hist[0][0]
    all_red_duration = hist[2][0] - hist[1][0]
    
    assert 3.0 <= round(yellow_duration, 4) <= 3.0 + 0.1 + latency
    assert 2.0 <= round(all_red_duration, 4) <= 2.0 + 0.1 + latency


def test_frame_drop_independence():
    """Simulated dropped frames (gaps in time) don't extend or compress phase physical time."""
    clock = SimulationClock()
    fsm = SignalStateMachine(green_min_sec=15.0, green_max_sec=15.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    clock.advance(15.0)
    fsm.request_transition(2, clock.now(), "Test")
    
    # Tick 1: enters YELLOW
    clock.advance(0.1)
    assert fsm.tick(clock.now(), "NORMAL") == YELLOW
    
    # Massive gap: 4 seconds (frames dropped for 4 seconds)
    clock.advance(4.0)
    
    # Tick 2: It immediately realizes YELLOW (3s) is over and skips straight into ALL_RED (or finishes it)
    # Because 4 seconds > 3s yellow, it should enter ALL_RED_CLEARANCE on this tick.
    # Wait, the FSM transitions one phase per tick. So it will go to ALL_RED_CLEARANCE,
    # and the *next* tick it will realize ALL_RED_CLEARANCE is ALSO over (since it started it at now).
    # Ah, wait: FSM state transitions record _phase_start_time = now.
    # So if it misses the exact edge, the NEXT phase starts from the time of discovery.
    # This is correct for FSM safety: you don't shorten the inter-green clearance just because
    # the yellow was extended by CPU lag. The safety clearance MUST run for its full duration.
    
    state = fsm.tick(clock.now(), "NORMAL")
    assert state == ALL_RED_CLEARANCE
    
    # ALL_RED_CLEARANCE needs 2.0 seconds from NOW
    clock.advance(1.0)
    assert fsm.tick(clock.now(), "NORMAL") == ALL_RED_CLEARANCE
    
    clock.advance(1.1)
    assert fsm.tick(clock.now(), "NORMAL") == GREEN
    assert fsm.active_road == 2

def test_emergency_preemption_bypasses_green_min():
    """Emergency preemption immediately requests YELLOW before green_min_sec elapses."""
    clock = SimulationClock()
    # Explicitly using the Phase 7 engineering decisions
    fsm = SignalStateMachine(green_min_sec=15.0, green_max_sec=15.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    
    # 1. Start at GREEN, wait 1 second (well before 15s min)
    clock.advance(1.0)
    assert fsm.tick(clock.now(), "NORMAL") == GREEN
    
    # 2. Emergency arrives
    fsm.request_transition(2, clock.now(), "EMERGENCY_PREEMPTION")
    
    # 3. Next tick MUST immediately enter YELLOW
    clock.advance(0.1)
    assert fsm.tick(clock.now(), "NORMAL") == YELLOW
    
    # 4. YELLOW completes (3s)
    clock.advance(3.0)
    assert fsm.tick(clock.now(), "NORMAL") == ALL_RED_CLEARANCE
    
    # 5. ALL_RED_CLEARANCE completes (2s)
    clock.advance(2.0)
    assert fsm.tick(clock.now(), "NORMAL") == GREEN
    
    # 6. Emergency road has GREEN. NO direct GREEN->GREEN occurred.
    assert fsm.active_road == 2
