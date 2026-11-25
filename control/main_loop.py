"""
control/main_loop.py
=====================
Main pipeline orchestrator for the UVH-26 4-way junction.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, List

from control.clock import Clock
from control.decision_store import DecisionStore, TrafficDecision
from system_health.health_monitor import HealthMonitor
from control.signal_state_machine import SignalStateMachine

logger = logging.getLogger(__name__)

_ALL_ROADS: List[int] = [1, 2, 3, 4]


class RoundRobinScheduler:
    """Cycles through roads in fixed order."""

    def __init__(self, roads: List[int] = None):
        self._roads = roads if roads is not None else list(_ALL_ROADS)
        self._index = 0

    def next_road(self) -> int:
        road = self._roads[self._index % len(self._roads)]
        self._index += 1
        return road

    def reset(self):
        self._index = 0


def control_loop(
    clock: Clock,
    decision_store: DecisionStore,
    health_monitor: HealthMonitor,
    signal_controller: SignalStateMachine,
    control_loop_hz: float = 20.0,
    system_running: callable = lambda: True,
    sleep_fn: callable = time.sleep,
    analytics_logger = None
) -> None:
    """The main decoupled orchestrator loop.
    
    Parameters
    ----------
    clock             : Provider of time (RealtimeClock or SimulationClock).
    decision_store    : Shared state from the decision pipeline.
    health_monitor    : Authority for system health.
    signal_controller : FSM executing signal sequences.
    control_loop_hz   : Polling rate in Hz.
    system_running    : Predicate to keep looping.
    sleep_fn          : Function to pause the thread (for deterministic testing/simulation).
    analytics_logger  : Optional Phase 10 background logger.
    """
    period = 1.0 / control_loop_hz
    rr = RoundRobinScheduler()
    last_mode = None
    
    # State tracking for signal transitions
    last_signal_state = signal_controller.state
    last_active_road = signal_controller.active_road

    # Track last decision timestamp to avoid duplicate snapshot logging
    last_decision_ts = None

    while system_running():
        now = clock.now()
        
        # Single source of truth for health
        health = health_monitor.get_snapshot()
        system_mode = health.system_mode
        
        if system_mode != last_mode:
            logger.info(
                "[MainLoop] system_mode changed: %s → %s",
                last_mode, system_mode,
            )
            last_mode = system_mode

        # Non-blocking fetch of latest decision + TTL check
        latest_decision, stale = decision_store.get_latest(now)
        
        # Analytics hook: log road states when a new decision arrives
        if analytics_logger and latest_decision is not None and latest_decision.timestamp != last_decision_ts:
            analytics_logger.log_road_states(latest_decision.road_states, latest_decision.timestamp)
            last_decision_ts = latest_decision.timestamp
        
        current_reason = "No decision yet"
        
        if system_mode == "OFFLINE":
            signal_controller.force_offline(now)
            current_reason = "OFFLINE failsafe"
            logger.warning("[MainLoop] OFFLINE — signal forced to failsafe")
            
        elif system_mode == "DEGRADED" or stale:
            next_road = rr.next_road()
            current_reason = "DEGRADED mode" if system_mode == "DEGRADED" else "STALE decision"
            latest_decision = TrafficDecision(
                timestamp=now,
                selected_road=next_road,
                decision_reason=current_reason,
                road_states=[],
                active_emergencies=[],
                recommended_green_duration=15.0,
                system_mode="DEGRADED" if system_mode == "DEGRADED" else "NORMAL",
                fairness_cap_activated=False
            )
            signal_controller.request_transition(next_road, now, reason=current_reason)
            logger.info("[MainLoop] %s — round-robin selected road=%d", current_reason, next_road)
            
        else:
            if latest_decision is not None:
                # NORMAL or EMERGENCY
                current_reason = latest_decision.decision_reason
                signal_controller.request_transition(
                    latest_decision.selected_road, 
                    now, 
                    reason=current_reason
                )
                logger.debug(
                    "[MainLoop] decision applied: road=%d", 
                    latest_decision.selected_road
                )
            else:
                next_road = rr.next_road()
                signal_controller.request_transition(next_road, now, reason=current_reason)

        signal_controller.tick(now, system_mode)
        
        # Detect signal transition
        current_signal_state = signal_controller.state
        current_active_road = signal_controller.active_road
        
        if current_signal_state != last_signal_state or current_active_road != last_active_road:
            if analytics_logger:
                analytics_logger.log_signal_transition(
                    timestamp=now,
                    from_road=last_active_road,
                    to_road=current_active_road,
                    reason=current_reason,
                    fairness_cap_activated=getattr(latest_decision, 'fairness_cap_activated', False) if latest_decision else False
                )
            last_signal_state = current_signal_state
            last_active_road = current_active_road
        
        # Determine how long to sleep
        elapsed_work = clock.now() - now
        sleep_time = max(0.0, period - elapsed_work)
        sleep_fn(sleep_time)
