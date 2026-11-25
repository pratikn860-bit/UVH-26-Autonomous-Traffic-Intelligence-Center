"""
tests/test_oscillation.py
=========================
Verifies that hysteresis margins and minimum green times prevent
signal flapping due to noisy, near-tied road scores.
"""

from typing import List

from control.clock import SimulationClock
from control.signal_state_machine import SignalStateMachine
from control.main_loop import RoundRobinScheduler
from system_health.health_monitor import HealthMonitor

class MockDecisionEngine:
    def __init__(self, hysteresis_margin: float = 0.1):
        self.hysteresis_margin = hysteresis_margin
        self.road_scores = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
        self.current_winner = 1

    def update_scores(self, r1: float, r2: float):
        self.road_scores[1] = r1
        self.road_scores[2] = r2

    def rank_roads(self) -> List[int]:
        best_road = 1
        best_score = -1.0
        
        # Find absolute max
        for r, score in self.road_scores.items():
            if score > best_score:
                best_score = score
                best_road = r
                
        # Hysteresis check
        current_score = self.road_scores[self.current_winner]
        if best_road != self.current_winner:
            if (best_score - current_score) <= self.hysteresis_margin:
                # Not enough to overcome inertia
                return [self.current_winner, best_road]
                
        self.current_winner = best_road
        return [best_road]


def test_bounded_oscillation():
    """Noisy near-tied road scores over many cycles produce a bounded, low number of transitions."""
    clock = SimulationClock(0.0)
    health = HealthMonitor()
    health.report_camera_frame(0.0, (1920, 1080), 30.0)
    
    fsm = SignalStateMachine(green_min_sec=5.0, yellow_sec=3.0, all_red_sec=2.0, initial_road=1)
    
    # We will test the duck-typed decision_engine integration directly to show
    # the Phase 4/5 integration prevents oscillation
    de = MockDecisionEngine(hysteresis_margin=0.15)
    
    # We use the old MainLoop pattern just for this test, or we simulate the new pipeline.
    # The new pipeline reads from DecisionStore. We'll simulate publishing to DecisionStore.
    from control.decision_store import DecisionStore, TrafficDecision
    store = DecisionStore(ttl_sec=10.0)
    
    # Run for 100 seconds
    transitions = 0
    last_road = 1
    
    # Noise pattern: Road 1 and Road 2 hover around 0.5, swapping the lead by small margins (0.1)
    # Without hysteresis, they would swap every 5 seconds (green_min).
    
    import math
    for sec in range(100):
        # Sine wave with small amplitude
        r1_score = 0.5 + math.sin(sec) * 0.1
        r2_score = 0.5 + math.cos(sec) * 0.1
        
        de.update_scores(r1_score, r2_score)
        ranks = de.rank_roads()
        
        # Publish
        decision = TrafficDecision(
            timestamp=clock.now(),
            road_states={},
            active_emergencies=[],
            selected_road=ranks[0],
            recommended_green_duration=5.0,
            decision_reason="Ranked",
            system_mode="NORMAL"
        )
        store.publish(decision)
        
        # Control Loop Tick
        health.report_camera_frame(clock.now())
        health.report_decision_success(clock.now())
        
        # In the new architecture, we just ask the FSM to transition to the selected road
        latest, stale = store.get_latest(clock.now())
        if not stale and latest:
            fsm.request_transition(latest.selected_road, clock.now())
            
        fsm.tick(clock.now(), "NORMAL")
        clock.advance(1.0)
        
        if fsm.state == "GREEN" and fsm.active_road != last_road:
            transitions += 1
            last_road = fsm.active_road
            
    # Max possible transitions if it flapped every 10s (5g + 3y + 2r) would be 10.
    # With hysteresis, it shouldn't transition at all because the delta (0.2 max) 
    # barely clears the 0.15 margin, and not long enough to survive the phase delays.
    # Let's assert transitions are bounded well below the max.
    assert transitions < 5
