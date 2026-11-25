"""
control/decision_store.py
=========================
Lock-protected, non-blocking bridge between the AI pipeline and the control loop.
"""

import os
import threading
from dataclasses import dataclass
from typing import Optional, List, Any

from schemas.contracts import SystemMode


def is_immediate_emergency_publication_enabled() -> bool:
    """Check if immediate emergency alert publication is enabled via feature flag.
    Default is FALSE.
    """
    return os.environ.get("UVH26_IMMEDIATE_EMERGENCY_PUBLICATION", "false").lower() in ("true", "1", "yes")


@dataclass
class TrafficDecision:
    """A single decision published by the traffic analytics engine."""
    timestamp: float
    road_states: dict  # specific road state metrics (e.g. loads)
    active_emergencies: List[object]
    selected_road: int
    recommended_green_duration: float
    decision_reason: str
    system_mode: SystemMode
    fairness_cap_activated: bool = False


class DecisionStore:
    """A bounded store holding only the latest traffic decision."""
    def __init__(self, ttl_sec: float = 60.0):
        self._lock = threading.RLock()
        self._latest: Optional[TrafficDecision] = None
        self._ttl_sec = ttl_sec
        self._immediate_emergencies: dict[tuple[int, int], Any] = {}
        self._sse_listeners: set = set()

    def register_sse_listener(self, loop: Any, event: Any) -> None:
        """Register an (asyncio loop, asyncio.Event) pair for immediate SSE wakeup."""
        with self._lock:
            self._sse_listeners.add((loop, event))

    def unregister_sse_listener(self, loop: Any, event: Any) -> None:
        """Unregister an SSE wakeup listener."""
        with self._lock:
            self._sse_listeners.discard((loop, event))

    def _notify_sse_listeners(self) -> None:
        with self._lock:
            listeners = list(self._sse_listeners)
        for loop, ev in listeners:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(ev.set)
            except Exception:
                pass

    def publish_immediate_emergency(self, event: Any) -> None:
        """Publish an immediate emergency notification as soon as tracker confirms it."""
        with self._lock:
            key = (getattr(event, "road_id", 0), getattr(event, "track_id", 0))
            self._immediate_emergencies[key] = event
        self._notify_sse_listeners()

    def clear_immediate_emergency(self, road_id: int, track_id: int) -> None:
        """Clear an immediate emergency notification when track cleared."""
        with self._lock:
            self._immediate_emergencies.pop((road_id, track_id), None)
        self._notify_sse_listeners()

    def get_immediate_emergencies(self) -> List[Any]:
        """Fetch all currently active immediate emergency notifications."""
        with self._lock:
            return list(self._immediate_emergencies.values())

    def publish(self, decision: TrafficDecision) -> None:
        """Publish a new decision from the inference pipeline."""
        with self._lock:
            self._latest = decision
            if decision and decision.active_emergencies is not None:
                self._immediate_emergencies = {
                    (getattr(e, "road_id", 0), getattr(e, "track_id", 0)): e
                    for e in decision.active_emergencies
                    if getattr(e, "state", "") != "CLEARED"
                }

    def clear(self) -> None:
        """Clear the stored decision and immediate emergencies."""
        with self._lock:
            self._latest = None
            self._immediate_emergencies.clear()

    def get_latest(self, now: float) -> tuple[Optional[TrafficDecision], bool]:
        """Fetch the latest decision and a stale flag.
        
        Returns:
            (decision, stale: bool)
        """
        with self._lock:
            decision = self._latest
            if decision is None:
                return None, True
            
            stale = (now - decision.timestamp) > self._ttl_sec
            return decision, stale
