"""
control/signal_state_machine.py
================================
Traffic signal FSM for the UVH-26 4-way junction.

States
------
GREEN              : One road has green; others are red.
YELLOW             : Safety transition phase before clearing the green.
ALL_RED_CLEARANCE  : All signals red — inter-green safety interval.
FLASHING_RED_FAILSAFE : System OFFLINE; all signals flash red.

Timing limits
-------------
    Normal road GREEN max   : green_max_sec      (default 15 s)
    Emergency road GREEN max : emergency_max_sec  (default 30 s)

Transition rules
----------------
Normal:
    GREEN → YELLOW              (after green_min_sec + request_transition call OR exceeds max)
    YELLOW → ALL_RED_CLEARANCE  (after yellow_sec)
    ALL_RED_CLEARANCE → GREEN   (after all_red_sec; green road = next_road)

OFFLINE failsafe:
    GREEN → YELLOW → ALL_RED_CLEARANCE → FLASHING_RED_FAILSAFE
    FLASHING_RED_FAILSAFE → ALL_RED_CLEARANCE → GREEN  (on recovery)

Key design constraints
----------------------
* Timing is computed via `elapsed = now - phase_start_time`.
* `now` is explicitly injected via tick(now) and request_transition(..., now).
* The FSM never calls time.time() internally.
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# State constants
# ---------------------------------------------------------------------------

GREEN               = "GREEN"
YELLOW              = "YELLOW"
ALL_RED_CLEARANCE   = "ALL_RED_CLEARANCE"
FLASHING_RED_FAILSAFE = "FLASHING_RED_FAILSAFE"


class SignalStateMachine:
    """Traffic signal finite-state machine.

    Parameters
    ----------
    green_min_sec      : minimum seconds a road stays green before transition allowed
    green_max_sec      : maximum seconds a NORMAL road stays green (hard cap, default 15 s)
    emergency_max_sec  : maximum seconds an EMERGENCY road stays green (hard cap, default 30 s)
    yellow_sec         : seconds to spend in YELLOW (safety clearance)
    all_red_sec        : seconds to spend in ALL_RED_CLEARANCE (inter-green gap)
    initial_road       : road ID that starts on green (default 1)
    """

    def __init__(
        self,
        green_min_sec:     float = 15.0,
        green_max_sec:     float = 15.0,
        emergency_max_sec: float = 30.0,
        yellow_sec:        float = 3.0,
        all_red_sec:       float = 2.0,
        initial_road:      int   = 1,
    ):
        self._green_min       = green_min_sec
        self._green_max       = green_max_sec
        self._emergency_max   = emergency_max_sec
        self._yellow_sec      = yellow_sec
        self._all_red_sec     = all_red_sec

        self._state:           str           = GREEN
        self._active_road:     int           = initial_road
        self._next_road:       Optional[int] = None

        self._phase_start_time: float        = 0.0

        # Track whether the current GREEN phase was triggered by emergency
        self._current_phase_is_emergency: bool = False

        # Set when OFFLINE is detected
        self._pending_failsafe:            bool = False
        self._transition_requested:        bool = False
        self._emergency_preemption:        bool = False
        self._emergency_preemption_latched: bool = False

    # =========================================================================
    # Public API
    # =========================================================================

    @property
    def state(self) -> str:
        """Current FSM state string."""
        return self._state

    @property
    def active_road(self) -> Optional[int]:
        """Road ID currently holding green, or None if not in GREEN."""
        return self._active_road if self._state == GREEN else None

    @property
    def emergency_preemption_latched(self) -> bool:
        """True while an emergency target is latched across YELLOW -> ALL_RED -> GREEN."""
        return self._emergency_preemption_latched

    def get_phase_start_time(self) -> float:
        return self._phase_start_time

    def request_transition(self, target_road: int, now: float, reason: str = "") -> bool:
        """Request that the signal switch to target_road at the next safe opportunity.

        Returns True if the request was accepted, False if ignored.
        """
        if self._state in (FLASHING_RED_FAILSAFE, ALL_RED_CLEARANCE):
            logger.warning(
                "[SignalFSM] request_transition(%d) ignored — state=%s",
                target_road, self._state,
            )
            return False
        if self._state == YELLOW:
            if self._emergency_preemption_latched:
                if reason != "EMERGENCY_PREEMPTION":
                    # Protect latched emergency target from NORMAL_PRIORITY / stale overrides
                    return False
                if target_road == self._next_road:
                    # Idempotent duplicate emergency request: preserve target and clearance timers
                    return True
                # Legitimate emergency-to-emergency in-place retargeting (preserves YELLOW start time)
                self._next_road = target_road
                return True
            if reason == "EMERGENCY_PREEMPTION":
                self._next_road = target_road
                self._emergency_preemption_latched = True
                return True
            self._next_road = target_road
            return True

        # In GREEN: accept and flag
        if target_road == self._active_road:
            if reason == "EMERGENCY_PREEMPTION":
                self._current_phase_is_emergency = True
            
            # Cancel any pending transition to other roads
            self._transition_requested = False
            self._next_road = None
            self._emergency_preemption = False
            return False  # Already green on this road

        self._next_road = target_road
        self._transition_requested = True
        if reason == "EMERGENCY_PREEMPTION":
            self._emergency_preemption = True
        return True

    def tick(self, now: float, system_mode: str) -> str:
        """Advance the FSM based on elapsed time.

        Parameters
        ----------
        now         : current time from a Clock
        system_mode : one of "NORMAL", "DEGRADED", "EMERGENCY", "OFFLINE"

        Returns
        -------
        The current state.
        """
        offline = system_mode == "OFFLINE"
        elapsed = round(now - self._phase_start_time, 4)

        if offline and not self._pending_failsafe:
            self._pending_failsafe = True
            logger.warning("[SignalFSM] OFFLINE detected — pending failsafe entry")

        if not offline and self._pending_failsafe and self._state == FLASHING_RED_FAILSAFE:
            self._pending_failsafe = False
            logger.info("[SignalFSM] health recovered — beginning recovery sequence")
            self._enter(ALL_RED_CLEARANCE, now)
            return self._state

        state = self._state

        if state == GREEN:
            # Pick the correct max based on whether this phase is emergency
            effective_max = (
                self._emergency_max
                if self._current_phase_is_emergency
                else self._green_max
            )

            meets_min_green   = elapsed >= self._green_min or self._emergency_preemption or self._pending_failsafe
            exceeds_max_green = elapsed >= effective_max

            # Force transition if max exceeded, OR if transition requested after min
            can_transition = (self._transition_requested and meets_min_green) or exceeds_max_green

            if can_transition or (self._pending_failsafe and meets_min_green):
                if exceeds_max_green and not self._transition_requested:
                    logger.warning(
                        "[SignalFSM] Road %d exceeded %s max (%ss at %.1fs) — forcing YELLOW",
                        self._active_road,
                        "EMERGENCY" if self._current_phase_is_emergency else "NORMAL",
                        effective_max,
                        elapsed,
                    )
                self._enter(YELLOW, now)

        elif state == YELLOW:
            if elapsed >= self._yellow_sec:
                self._enter(ALL_RED_CLEARANCE, now)

        elif state == ALL_RED_CLEARANCE:
            if elapsed >= self._all_red_sec:
                if self._pending_failsafe:
                    self._enter(FLASHING_RED_FAILSAFE, now)
                else:
                    target = self._next_road if self._next_road else self._active_road
                    self._active_road = target
                    self._next_road   = None
                    self._transition_requested = False
                    # Mark whether the NEW green phase is emergency, then release the transition latch
                    self._current_phase_is_emergency = (
                        self._emergency_preemption_latched or self._emergency_preemption
                    )
                    self._emergency_preemption_latched = False
                    self._emergency_preemption = False
                    self._enter(GREEN, now)

        elif state == FLASHING_RED_FAILSAFE:
            pass

        return self._state

    def force_offline(self, now: float) -> None:
        """Immediately signal OFFLINE to the FSM."""
        if not self._pending_failsafe:
            self._pending_failsafe = True
            logger.warning("[SignalFSM] force_offline() called")
        if self._state == ALL_RED_CLEARANCE:
            self._enter(FLASHING_RED_FAILSAFE, now)

    # =========================================================================
    # Internal helpers
    # =========================================================================

    def _enter(self, new_state: str, now: float) -> None:
        logger.info(
            "[SignalFSM] %s → %s  (road=%s, emergency_phase=%s)",
            self._state, new_state, self._active_road,
            self._current_phase_is_emergency,
        )
        self._state = new_state
        self._phase_start_time = now

        # Latch emergency target when entering YELLOW from an emergency preemption,
        # and reset the pre-YELLOW request flag.
        if new_state == YELLOW:
            if self._emergency_preemption:
                self._emergency_preemption_latched = True
            self._emergency_preemption = False
        elif new_state == FLASHING_RED_FAILSAFE:
            self._emergency_preemption_latched = False
            self._emergency_preemption = False
