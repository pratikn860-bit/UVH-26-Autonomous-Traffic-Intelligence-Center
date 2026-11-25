"""
decision/road_load.py
=====================
Traffic decision engine to compute road load scores and rank roads by priority.
This module is a pure function of RoadStates and normalizers; it applies NO fairness logic.
"""

from collections import deque
from typing import List, Dict, Any
from schemas.contracts import RoadState
from configs.constants import ROAD_LOAD_WEIGHTS

# Module-level default normalizer dict to satisfy the signature if needed,
# though it's better to pass it in.
class RoadLoadEngine:
    """
    Traffic decision engine (Phase 4).
    Calculates road_load_score for each road and ranks them.
    Maintains a rolling normalization history explicitly per instance.
    """
    def __init__(self, normalization_window: int = 300):
        self.normalization_window = normalization_window
        self.normalizers: Dict[str, Dict[int, deque]] = {}
        
    def _normalize(self, value: float, metric_key: str, road_id: int) -> float:
        if metric_key not in self.normalizers:
            self.normalizers[metric_key] = {}
        if road_id not in self.normalizers[metric_key]:
            self.normalizers[metric_key][road_id] = deque(maxlen=self.normalization_window)
            
        window = self.normalizers[metric_key][road_id]
        window.append(value)
        
        historical_max = max(window) if window else 0.0
        if historical_max <= 0.0:
            return 0.0
            
        return min(1.0, value / historical_max)
        
    def _compute_road_load_score(self, state: RoadState) -> float:
        w = ROAD_LOAD_WEIGHTS
        rid = state.road_id.value
        
        norm_pce = self._normalize(state.pce_load, 'pce', rid)
        norm_queue = self._normalize(state.queue_length, 'queue', rid)
        norm_waiting = self._normalize(state.avg_waiting_time, 'waiting', rid)
        
        # Congestion is already [0, 1]
        score = (
            w['pce'] * norm_pce +
            w['queue'] * norm_queue +
            w['waiting'] * norm_waiting +
            w['congestion'] * state.congestion_level
        )
        
        state.road_load_score = score
        return score

    def rank_roads(self, states: List[RoadState]) -> List[RoadState]:
        """
        Sort roads descending by road_load_score.
        Ties broken by avg_waiting_time descending, then road_id descending.
        
        Cold-Start Policy:
        The first observation for a metric on a given road acts as its historical max.
        This forces the first frame's normalized values to 1.0 (assuming value > 0).
        This guarantees mathematical stability (no divide-by-zero, bounded scale) and 
        breaks ties deterministically without artificial warmup periods.
        """
        for state in states:
            self._compute_road_load_score(state)
            
        return sorted(states, key=lambda s: (s.road_load_score, s.avg_waiting_time, s.road_id.value), reverse=True)
