import logging
from typing import Dict, List, Optional
from schemas.contracts import RoadState, RoadId


class FairnessScheduler:
    """
    Traffic fairness scheduler (Phase 5 + Step 12 round-robin fairness cursor).

    Supports two modes:
    - round_robin=False (default for legacy unit tests): hard consecutive-cycle cap
      against load-ranked RoadStates.
    - round_robin=True (used by VideoPipeline): deterministic 4-road rotation
      (ROAD_1 -> ROAD_2 -> ROAD_3 -> ROAD_4 -> ROAD_1) via an explicit fairness
      cursor so no operational road can be starved by high load or missing telemetry.
    """

    ROTATION_ORDER: List[RoadId] = [
        RoadId.ROAD_1,
        RoadId.ROAD_2,
        RoadId.ROAD_3,
        RoadId.ROAD_4,
    ]

    def __init__(self, max_consecutive_priority: int = 2, round_robin: bool = False):
        self.max_consecutive = max_consecutive_priority
        self.round_robin = round_robin
        self.consecutive_counts: Dict[RoadId, int] = {r: 0 for r in RoadId}
        self.last_served: Dict[RoadId, float] = {r: 0.0 for r in RoadId}
        self.normal_green_grants: Dict[RoadId, int] = {r: 0 for r in RoadId}
        self.last_cap_activated = False
        self._cursor_index: int = 0  # Points to the last/current normal-served road in ROTATION_ORDER

    def select_next_road(
        self, ranked_states: List[RoadState], current_green: Optional[RoadId]
    ) -> Optional[RoadId]:
        """Select the next eligible road for normal priority without starving any road."""
        if not ranked_states:
            self.last_cap_activated = False
            return None

        # 1. Stamp persisted history onto incoming RoadState objects
        for state in ranked_states:
            state.consecutive_priority_count = self.consecutive_counts.get(state.road_id, 0)
            state.last_served_timestamp = self.last_served.get(state.road_id, 0.0)

        if self.round_robin:
            available = {s.road_id for s in ranked_states}
            eligible_order = [r for r in self.ROTATION_ORDER if r in available]
            if not eligible_order:
                self.last_cap_activated = False
                return ranked_states[0].road_id

            # Advance from the current cursor position to the next operational road
            for offset in range(1, len(self.ROTATION_ORDER) + 1):
                candidate = self.ROTATION_ORDER[(self._cursor_index + offset) % len(self.ROTATION_ORDER)]
                if candidate in available:
                    # Mark cap activated when the top-load road is bypassed in favor of fair rotation
                    self.last_cap_activated = (candidate != ranked_states[0].road_id)
                    return candidate

            self.last_cap_activated = False
            return eligible_order[0]

        # Legacy consecutive-cap mode (preserved for existing unit tests)
        self.last_cap_activated = ranked_states[0].consecutive_priority_count >= self.max_consecutive

        for state in ranked_states:
            if state.consecutive_priority_count >= self.max_consecutive:
                continue
            return state.road_id

        logging.warning(
            "ALL-ROADS-AT-CAP reached: all candidate roads exceed max_consecutive_priority. Resetting all counters to 0."
        )
        for r in self.consecutive_counts:
            self.consecutive_counts[r] = 0

        for state in ranked_states:
            state.consecutive_priority_count = 0

        return ranked_states[0].road_id

    def update_priority_counters(
        self, states: List[RoadState], selected_road: RoadId, current_timestamp: float
    ):
        """Record a normal GREEN service grant and advance the fairness cursor."""
        road_enum = RoadId(selected_road) if not isinstance(selected_road, RoadId) else selected_road

        for r in self.consecutive_counts:
            if r == road_enum:
                self.consecutive_counts[r] += 1
                self.last_served[r] = current_timestamp
            else:
                self.consecutive_counts[r] = 0

        self.normal_green_grants[road_enum] = self.normal_green_grants.get(road_enum, 0) + 1
        if road_enum in self.ROTATION_ORDER:
            self._cursor_index = self.ROTATION_ORDER.index(road_enum)

        for state in states:
            state.consecutive_priority_count = self.consecutive_counts.get(state.road_id, 0)
            state.last_served_timestamp = self.last_served.get(state.road_id, 0.0)
