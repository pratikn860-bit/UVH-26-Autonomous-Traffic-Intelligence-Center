"""
control/clock.py
================
Time abstraction for the UVH-26 control loop.

This module provides the single source of time for all signal duration math.
Modules must NEVER call time.time() directly for control flow.
"""

import time
from typing import Protocol


class Clock(Protocol):
    """Protocol for abstracting time."""
    def now(self) -> float:
        """Return the current time in seconds."""
        ...


class RealtimeClock:
    """A clock driven by the system wall-clock."""
    def now(self) -> float:
        return time.time()


class SimulationClock:
    """A deterministic clock driven by injected timestamps.
    Used for REPLAY_MODE, OFFLINE_FAST_MODE, and deterministic tests.
    """
    def __init__(self, initial_time: float = 0.0):
        self._now = initial_time

    def now(self) -> float:
        return self._now

    def set(self, timestamp: float) -> None:
        """Set the clock to a specific timestamp."""
        self._now = timestamp

    def advance(self, seconds: float) -> None:
        """Advance the clock by a relative duration."""
        self._now = round(self._now + seconds, 6)
