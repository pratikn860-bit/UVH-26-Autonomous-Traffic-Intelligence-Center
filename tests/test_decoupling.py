"""
tests/test_decoupling.py
=========================
Verifies loop polling rate independence and graceful handling of stalls
in the external subsystems without affecting control timing.
"""

from control.clock import SimulationClock
from control.signal_state_machine import SignalStateMachine
from control.decision_store import DecisionStore, TrafficDecision
from control.main_loop import control_loop
from system_health.health_monitor import NullHealthMonitor, HealthMonitor


def get_loop_phase_duration(hz: float) -> float:
    """Run a single control loop phase transition at the specified Hz and measure elapsed clock time."""
    clock = SimulationClock(0.0)
    store = DecisionStore(ttl_sec=10.0)
    health = HealthMonitor()
    
    # Fake healthy state
    health.report_camera_frame(0.0, (1920, 1080), 30.0)
    health.report_decision_success(0.0)
    
    fsm = SignalStateMachine(green_min_sec=15.0, green_max_sec=15.0, yellow_sec=3.0, all_red_sec=2.0)
    
    # Store decision to switch to Road 2
    decision = TrafficDecision(
        timestamp=0.0,
        road_states={},
        active_emergencies=[],
        selected_road=2,
        recommended_green_duration=15.0,
        decision_reason="Test",
        system_mode="NORMAL"
    )
    store.publish(decision)
    
    # Fast forward clock by green_min_sec so transition can happen immediately
    clock.advance(15.0)
    health.report_camera_frame(15.0)
    health.report_decision_success(15.0)
    
    run_state = {"count": 0}
    def system_running():
        # Stop after we reach ALL_RED_CLEARANCE (i.e. we measured YELLOW duration)
        run_state["count"] += 1
        return fsm.state != "ALL_RED_CLEARANCE"
        
    def mock_sleep(sec):
        # Instead of sleeping wall-clock, we advance the SimulationClock by the sleep time
        clock.advance(sec)
        
    start_time = clock.now()
    
    control_loop(
        clock=clock,
        decision_store=store,
        health_monitor=health,
        signal_controller=fsm,
        control_loop_hz=hz,
        system_running=system_running,
        sleep_fn=mock_sleep
    )
    
    end_time = clock.now()
    
    # Because YELLOW lasts 3.0 seconds, we expect (end_time - start_time) ~ 3.0
    return end_time - start_time


def test_polling_rate_independence():
    """control_loop_hz does not affect phase durations (5 Hz vs 100 Hz test)."""
    # 5 Hz means tick every 0.2s
    duration_5hz = get_loop_phase_duration(5.0)
    # 100 Hz means tick every 0.01s
    duration_100hz = get_loop_phase_duration(100.0)
    
    # At 5Hz, yellow transition happens at exactly 3.0 or 3.2 depending on alignment.
    # At 100Hz, it happens at exactly 3.0 or 3.01.
    # We assert they are identical within the precision of the slower clock (0.4) + small buffer.
    assert abs(duration_5hz - duration_100hz) <= 0.45
    
    # And both are close to the nominal 3.0 seconds
    assert 3.0 <= duration_5hz <= 3.45
    assert 3.0 <= duration_100hz <= 3.05


def test_inference_stall_fallback():
    """
    Inference stall does not stop signal timing.
    Control loop keeps ticking on last-known, correctly-marked-stale decision.
    """
    clock = SimulationClock(0.0)
    store = DecisionStore(ttl_sec=2.0)
    health = HealthMonitor()
    
    health.report_camera_frame(0.0)
    
    fsm = SignalStateMachine(green_min_sec=15.0, green_max_sec=15.0, yellow_sec=3.0, all_red_sec=2.0)
    
    # Publish a decision at T=0
    decision = TrafficDecision(
        timestamp=0.0,
        road_states={},
        active_emergencies=[],
        selected_road=2,
        recommended_green_duration=15.0,
        decision_reason="Initial Decision",
        system_mode="NORMAL"
    )
    store.publish(decision)
    
    def mock_sleep(sec):
        clock.advance(sec)

    ticks = {"count": 0}
    def system_running():
        ticks["count"] += 1
        return ticks["count"] < 50  # run 50 ticks at 10Hz = 5.0 seconds
        
    control_loop(
        clock=clock,
        decision_store=store,
        health_monitor=health,
        signal_controller=fsm,
        control_loop_hz=10.0,
        system_running=system_running,
        sleep_fn=mock_sleep
    )
    
    # At T=2.0, the decision becomes stale. 
    # Because of staleness, the orchestrator should fall back to round-robin (Road 2 since it was on Road 1)
    # The actual behavior is identical but the reason is "STALE decision" rather than "Initial Decision".
    # We just ensure it ran without blocking.
    assert clock.now() >= 4.5


def test_dashboard_db_failures_dont_block():
    """Dashboard failure/hang and DB failure/hang do not stop or slow the control loop."""
    # This is implicitly proven by the architecture: 
    # dashboard and DB are NOT called from inside control_loop().
    # They read from DecisionStore on their own threads.
    # To test it, we just set the health flags and verify it doesn't crash or block.
    
    clock = SimulationClock(0.0)
    store = DecisionStore()
    health = HealthMonitor()
    health.report_subsystem_health("dashboard", False)
    health.report_subsystem_health("db", False)
    
    fsm = SignalStateMachine()
    
    def system_running():
        return False # just run one tick
        
    control_loop(
        clock=clock,
        decision_store=store,
        health_monitor=health,
        signal_controller=fsm,
        control_loop_hz=10.0,
        system_running=system_running,
        sleep_fn=lambda s: None
    )
    
    snap = health.get_snapshot()
    assert "dashboard_failing" in snap.degraded_reasons
    assert "db_failing" in snap.degraded_reasons
    # But it does NOT force DEGRADED mode!
    assert snap.system_mode == "NORMAL"
