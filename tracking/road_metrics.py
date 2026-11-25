"""
tracking/road_metrics.py
========================
Calculates per-road waiting times and congestion queues from non-emergency tracks.

This module is part of the Phase 3 AI/inference pipeline and runs upstream of
DecisionStore.publish() (Phase 4-6 territory). It is not called by the control_loop.
"""

import time
import math
import logging
from typing import List, Dict, Tuple, Optional
from schemas.contracts import Track, RoadId, RoadState
from configs.constants import EMERGENCY_CLASS_OFFSET

logger = logging.getLogger(__name__)

try:
    from shapely.geometry import Point, LineString
    _SHAPELY_AVAILABLE = True
except ImportError:
    _SHAPELY_AVAILABLE = False

# PCE Mapping as per typical Indian traffic standards
PCE_MAPPING = {
    0: 1.0,  # Hatchback
    1: 1.0,  # Sedan
    2: 1.0,  # SUV
    3: 1.0,  # MUV
    4: 3.0,  # Bus
    5: 3.0,  # Truck
    6: 0.75, # Three-wheeler
    7: 0.5,  # Two-wheeler
    8: 1.5,  # LCV
    9: 2.0, # Mini-bus
    10: 2.0, # Tempo-traveller
    11: 0.2, # Bicycle
    12: 1.5,  # Van
    13: 1.0  # Others
}

class MissingCategoryError(Exception):
    pass

def get_pce(category_id: int) -> float:
    if category_id not in PCE_MAPPING:
        raise MissingCategoryError(f"Category {category_id} not found in PCE mapping")
    return PCE_MAPPING[category_id]

class RoadMetrics:
    """
    Computes road-level congestion and waiting-time metrics.
    Uses a monotonic clock approach to remain immune to system clock jumps.
    """
    def __init__(self, 
                 grace_period_sec: float = 0.5,
                 stopped_velocity_threshold: float = 1.0,
                 stop_line_distance: float = 50.0,
                 stop_lines: Optional[Dict[RoadId, List[Tuple[float, float]]]] = None,
                 road_lengths: Optional[Dict[RoadId, float]] = None,
                 health_monitor = None):
        self.grace_period_sec = grace_period_sec
        self.stopped_velocity_threshold = stopped_velocity_threshold
        self.stop_line_distance = stop_line_distance
        self.health_monitor = health_monitor
        
        # Build Shapely LineStrings if available
        self.stop_lines = {}
        if stop_lines:
            for rid, coords in stop_lines.items():
                if _SHAPELY_AVAILABLE:
                    self.stop_lines[rid] = LineString(coords)
                else:
                    self.stop_lines[rid] = coords
                    
        self.road_lengths = road_lengths or {}
        
        # Maps track_id -> first monotonic timestamp it was seen stopped
        self.first_stopped_timestamp: Dict[int, float] = {}
        # Maps track_id -> last monotonic timestamp it was seen
        self.last_seen_timestamp: Dict[int, float] = {}

    def _dist_to_stop_line(self, track: Track) -> float:
        if not self.stop_lines or track.road_id not in self.stop_lines:
            # If no stop lines configured, default to 0 distance so threshold isn't blocked
            return 0.0 
            
        x, y, w, h = track.bbox
        bx, by = x + w / 2.0, y + h
        
        line = self.stop_lines[track.road_id]
        if _SHAPELY_AVAILABLE:
            return Point(bx, by).distance(line)
        else:
            # Fallback simple point-to-line distance for a 2-point segment
            p1, p2 = line[0], line[1]
            num = abs((p2[0] - p1[0])*(p1[1] - by) - (p1[0] - bx)*(p2[1] - p1[1]))
            den = math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
            return num / (den + 1e-6)

    def build_road_state(self, tracks: List[Track], current_timestamp: float) -> List[RoadState]:
        # Initialize metrics for empty-road handling
        metrics = {
            r: {
                "max_wait_time": 0.0, 
                "avg_wait_time": 0.0,
                "queue_pce": 0.0, 
                "queue_count": 0,
                "total_pce": 0.0,
                "total_count": 0,
                "density": 0.0,
                "congestion_ratio": 0.0,
                "sum_speed": 0.0,
                "calc_time_ms": 0.0
            } 
            for r in RoadId
        }

        # Track per-road timing
        road_start_times = {r: time.perf_counter() for r in RoadId}
        
        # Accumulators
        wait_times_per_road = {r: [] for r in RoadId}

        # 1. Update active tracks (non-emergency only)
        for t in tracks:
            # Emergency tracks never contribute to congestion/queue/waiting-time calculations
            if t.category_id >= EMERGENCY_CLASS_OFFSET:
                continue
            if t.road_id is None:
                continue

            rid = t.road_id
            track_id = t.track_id
            
            try:
                pce = get_pce(t.category_id)
            except MissingCategoryError as e:
                err_msg = str(e)
                logger.error(f"[RoadMetrics] {err_msg}. Dropping track {track_id}.")
                if self.health_monitor:
                    # Report as a visible signal without taking down the pipeline
                    self.health_monitor.report_worker_failure("RoadMetrics", f"Dropped invalid track: {err_msg}")
                continue
            
            metrics[rid]["total_pce"] += pce
            metrics[rid]["total_count"] += 1
            self.last_seen_timestamp[track_id] = current_timestamp

            # Check stopped conditions: velocity AND distance to stop line
            vx, vy = t.velocity
            speed = math.sqrt(vx**2 + vy**2)
            metrics[rid]["sum_speed"] += speed
            dist = self._dist_to_stop_line(t)
            
            is_stopped = (speed < self.stopped_velocity_threshold) and (dist <= self.stop_line_distance)

            if is_stopped:
                if track_id not in self.first_stopped_timestamp:
                    self.first_stopped_timestamp[track_id] = current_timestamp
                
                wait_time = current_timestamp - self.first_stopped_timestamp[track_id]
                wait_times_per_road[rid].append(wait_time)
                metrics[rid]["queue_pce"] += pce
                metrics[rid]["queue_count"] += 1
                
                if wait_time > metrics[rid]["max_wait_time"]:
                    metrics[rid]["max_wait_time"] = wait_time
            else:
                # Track is moving (or far from stop line).
                # Choice (a): Clear the entry immediately, resetting the wait clock next time it stops.
                if track_id in self.first_stopped_timestamp:
                    del self.first_stopped_timestamp[track_id]

        # Finalize metrics
        for rid in metrics:
            road_metrics = metrics[rid]
            waits = wait_times_per_road[rid]
            
            if waits:
                road_metrics["avg_wait_time"] = sum(waits) / len(waits)
                
            length = self.road_lengths.get(rid, 100.0) # default 100m
            road_metrics["density"] = road_metrics["total_pce"] / length
            
            # Simple congestion definition: queue_pce / total_capacity (assume capacity=length/6)
            capacity = length / 6.0
            road_metrics["congestion_ratio"] = min(1.0, road_metrics["queue_pce"] / capacity)
            
            # Record calculation time (per-road performance timing)
            calc_time = (time.perf_counter() - road_start_times[rid]) * 1000.0
            road_metrics["calc_time_ms"] = calc_time

        # 2. Prune tracks that have left the road or dropped by SORT's max_age
        stale_tracks = [tid for tid, last_seen in self.last_seen_timestamp.items() 
                        if current_timestamp - last_seen > self.grace_period_sec]

        for tid in stale_tracks:
            del self.last_seen_timestamp[tid]
            if tid in self.first_stopped_timestamp:
                del self.first_stopped_timestamp[tid]

        # Build and return the final RoadState objects
        states = []
        for rid in metrics:
            m = metrics[rid]
            avg_vel = m["sum_speed"] / m["total_count"] if m["total_count"] > 0 else 0.0
            state = RoadState(
                road_id=rid,
                count=m["total_count"],
                pce_load=m["total_pce"],
                queue_length=m["queue_count"],
                avg_waiting_time=m["avg_wait_time"],
                density=m["density"],
                velocity_avg=avg_vel,
                congestion_level=m["congestion_ratio"],
                # signal_state, consecutive_priority_count, and last_served_timestamp 
                # use their default values from the dataclass since Phase 3 doesn't know them.
            )
            # Store calc_time_ms somewhere if needed, but for now RoadState doesn't have it.
            # Could add it to the instance or return separately if required, but not in RoadState.
            states.append(state)

        return states
