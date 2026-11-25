"""
decision/emergency_manager.py
=============================
Phase 6: Emergency Preemption Manager.
Evaluates active emergency events and determines if they should override normal fairness scheduling.
"""

import logging
from typing import List, Tuple

from schemas.contracts import RoadId, EmergencyEvent
from configs.constants import MIN_EMERGENCY_CONFIDENCE

logger = logging.getLogger(__name__)


class EmergencyManager:
    """
    Emergency preemption manager.
    Acts as a safety interlock with veto power over Phase 5's normal priority picks.
    """

    def resolve_signal_decision(
        self, 
        fairness_pick: RoadId, 
        active_emergency_events: List[EmergencyEvent]
    ) -> Tuple[RoadId, str]:
        """
        Evaluate emergency events and decide whether to override the fairness pick.

        Parameters
        ----------
        fairness_pick : The road selected by the normal Phase 5 fairness scheduler.
        active_emergency_events : List of CURRENT emergency events.

        Returns
        -------
        Tuple of (chosen_road, reason_string). 
        Reason is either "NORMAL_PRIORITY" or "EMERGENCY_PREEMPTION".
        
        Note: CLEARED events must be excluded by the CALLER before invocation.
        Note on multiple emergencies: If multiple APPROACHING emergencies occur on 
        different roads simultaneously, this resolves them simply by highest 
        confidence. This is a simplification; a full multi-emergency arbitration 
        policy is flagged as a TODO for a future phase.
        
        IMPORTANT: Any valid active emergency always returns EMERGENCY_PREEMPTION,
        even when the emergency road matches the fairness pick.  This guarantees:
        (1) the FSM receives the preemption flag to bypass green_min_sec,
        (2) fairness counters are never advanced during an active emergency.
        """
        # Defensive assertion against contract violation
        for event in active_emergency_events:
            if event.state == "CLEARED":
                raise ValueError("CLEARED events must be excluded from active_emergency_events before calling resolve_signal_decision.")
                
        if not active_emergency_events:
            return fairness_pick, "NORMAL_PRIORITY"
            
        # Filter to APPROACHING events meeting the minimum confidence threshold
        valid_events = []
        for event in active_emergency_events:
            if event.state == "APPROACHING":
                if event.confidence >= MIN_EMERGENCY_CONFIDENCE:
                    valid_events.append(event)
                else:
                    logger.info("Ignoring emergency event %d on road %s due to low confidence (%.2f < %.2f)", 
                                event.event_id, event.road_id, event.confidence, MIN_EMERGENCY_CONFIDENCE)
                    
        if not valid_events:
            return fairness_pick, "NORMAL_PRIORITY"
            
        # Sort by confidence descending. 
        # In case of ties, use event_id as a deterministic tie-breaker (oldest event wins).
        valid_events.sort(key=lambda e: (e.confidence, -e.event_id), reverse=True)
        
        best_event = valid_events[0]
        
        if best_event.road_id is not None:
            # Resolve vehicle type name for logging
            from schemas.contracts import get_emergency_category_name
            vehicle_type = get_emergency_category_name(best_event.category_id)
            
            if best_event.road_id != fairness_pick:
                logger.warning("EMERGENCY PREEMPTION OVERRIDE: Overriding fairness pick %s with emergency on %s (confidence %.2f)",
                               fairness_pick, best_event.road_id, best_event.confidence)
            
            logger.info("Emergency detected: %s on Road %s", vehicle_type, best_event.road_id)
            logger.info("EMERGENCY PRIORITY: Road %s", best_event.road_id)
            logger.info("Road %s selected as NEXT GREEN due to emergency", best_event.road_id)
            return best_event.road_id, "EMERGENCY_PREEMPTION"
            
        return fairness_pick, "NORMAL_PRIORITY"
