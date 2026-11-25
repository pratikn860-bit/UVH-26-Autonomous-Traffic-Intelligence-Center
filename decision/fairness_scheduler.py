import logging
from typing import List, Optional
from schemas.contracts import RoadState, RoadId

class FairnessScheduler:
    """
    Traffic fairness scheduler (Phase 5).
    Maintains persistent state for priority selection and enforces a hard consecutive-cycle cap.
    """
    def __init__(self, max_consecutive_priority: int):
        self.max_consecutive = max_consecutive_priority
        self.consecutive_counts = {r: 0 for r in RoadId}
        self.last_served = {r: 0.0 for r in RoadId}
        self.last_cap_activated = False

    def select_next_road(self, ranked_states: List[RoadState], current_green: Optional[RoadId]) -> Optional[RoadId]:
        """
        current_green is currently accepted as part of the interface but is intentionally NOT used by the hard-cap fairness policy. 
        Eligibility is determined solely by ranked order and consecutive_priority_count. Signal-phase state remains the responsibility 
        of the signal controller.
        
        Stamps the persisted fairness state onto the incoming RoadState objects so the decision
        is made against the objects themselves. Returns the highest-ranked eligible road.
        """
        if not ranked_states:
            self.last_cap_activated = False
            return None
            
        # 1. Stamp history FIRST
        for state in ranked_states:
            state.consecutive_priority_count = self.consecutive_counts.get(state.road_id, 0)
            state.last_served_timestamp = self.last_served.get(state.road_id, 0.0)
            
        self.last_cap_activated = (ranked_states[0].consecutive_priority_count >= self.max_consecutive)
            
        # 2. Check eligibility strictly against the stamped object fields
        for state in ranked_states:
            if state.consecutive_priority_count >= self.max_consecutive:
                continue  # Hard cap exceeded, skip to next
            return state.road_id
            
        # 3. All roads at cap fallback
        logging.warning("ALL-ROADS-AT-CAP reached: all candidate roads exceed max_consecutive_priority. Resetting all counters to 0.")
        for r in self.consecutive_counts:
            self.consecutive_counts[r] = 0
            
        for state in ranked_states:
            state.consecutive_priority_count = 0
            
        return ranked_states[0].road_id

    def update_priority_counters(self, states: List[RoadState], selected_road: RoadId, current_timestamp: float):
        """
        Mutates the passed RoadState objects IN-PLACE to reflect the updated fairness state,
        while maintaining the scheduler's internal persistent counters.
        """
        # Update internal persistent state
        for r in self.consecutive_counts:
            if r == selected_road:
                self.consecutive_counts[r] += 1
                self.last_served[r] = current_timestamp
            else:
                self.consecutive_counts[r] = 0

        # Directly mutate the exact RoadState objects passed in
        for state in states:
            state.consecutive_priority_count = self.consecutive_counts.get(state.road_id, 0)
            state.last_served_timestamp = self.last_served.get(state.road_id, 0.0)
