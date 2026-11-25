"""
analytics/logger.py
===================
Asynchronous background writer for Phase 10 Analytics.
Enqueues analytics records without blocking the control hot-path.
"""

import logging
import queue
import threading
import time
from typing import List, Dict, Any, Optional
from schemas.contracts import RoadState

from analytics.db import AnalyticsDB

logger = logging.getLogger(__name__)

class AnalyticsLogger:
    """
    Background logger that buffers RoadState snapshots and signal transitions,
    and flushes them asynchronously to SQLite.
    
    Guarantees zero database calls in the calling thread (hot path).
    Implements a strict max buffer size with an overflow policy of dropping
    the oldest records.
    """
    def __init__(
        self,
        db_path: str,
        max_buffer_size: int = 5000,
        flush_batch_size: int = 50,
        flush_interval_seconds: float = 5.0,
    ):
        self.db_path = db_path
        self.max_buffer_size = max_buffer_size
        self.flush_batch_size = flush_batch_size
        self.flush_interval_seconds = flush_interval_seconds
        
        # Buffer
        self._queue = queue.Queue(maxsize=self.max_buffer_size)
        
        # Telemetry
        self.records_enqueued = 0
        self.records_flushed = 0
        self.records_dropped = 0
        self.writer_failures = 0
        
        # Thread control
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._db = AnalyticsDB(db_path)
        
    def start(self):
        """Start the background writer thread."""
        if not self._running:
            self._running = True
            self._thread = threading.Thread(target=self._writer_loop, daemon=True, name="AnalyticsWriter")
            self._thread.start()
            
    def stop(self):
        """Graceful shutdown. Stops accepting new records and flushes remaining."""
        if self._running:
            self._running = False
            if self._thread:
                self._thread.join(timeout=10.0)
                
    def _enqueue(self, item: Dict[str, Any]):
        """Non-blocking enqueue. Drops oldest if full."""
        if not self._running:
            return
            
        try:
            self._queue.put_nowait(item)
            self.records_enqueued += 1
        except queue.Full:
            # Overflow policy: drop oldest
            try:
                self._queue.get_nowait()
                self.records_dropped += 1
            except queue.Empty:
                pass
            
            try:
                self._queue.put_nowait(item)
                self.records_enqueued += 1
            except queue.Full:
                self.records_dropped += 1

    # --- Hot Path API (Non-Blocking) ---
    
    def validate_number(self, val):
        """Basic validation to ensure float/int safety."""
        if val is None:
            return 0.0
        try:
            return float(val)
        except (ValueError, TypeError):
            return 0.0

    def log_road_states(self, road_states: List[RoadState], timestamp: float):
        """Enqueue authoritative RoadState snapshots."""
        for rs in road_states:
            if rs.road_id is None:
                continue
            
            record = {
                "type": "road_state",
                "timestamp": self.validate_number(timestamp),
                "road_id": int(rs.road_id),
                "count": int(rs.count),
                "pce_load": self.validate_number(rs.pce_load),
                "density": self.validate_number(rs.density),
                "queue_length": int(rs.queue_length),
                "avg_waiting_time": self.validate_number(rs.avg_waiting_time),
                "congestion_level": self.validate_number(rs.congestion_level),
                "road_load_score": self.validate_number(rs.road_load_score),
                "signal_state": str(rs.signal_state)
            }
            self._enqueue(record)

    def log_signal_transition(self, timestamp: float, from_road: Optional[int], to_road: Optional[int], reason: str, fairness_cap_activated: bool = False):
        """Enqueue an authoritative signal transition."""
        if to_road is None and from_road is None and "failsafe" not in reason:
            return
            
        record = {
            "type": "signal_transition",
            "timestamp": self.validate_number(timestamp),
            "from_road": int(from_road) if from_road is not None else None,
            "to_road": int(to_road) if to_road is not None else None,
            "reason": str(reason),
            "fairness_cap_activated": int(fairness_cap_activated)
        }
        self._enqueue(record)

    # --- Background Writer Thread ---
    
    def _writer_loop(self):
        try:
            self._db.connect()
        except Exception as e:
            logger.error(f"Analytics DB connect failed: {e}")
            self.writer_failures += 1
            return

        batch_road_states = []
        batch_transitions = []
        last_flush_time = time.time()
        
        while self._running or not self._queue.empty():
            try:
                # Block for a short time to allow accumulating a batch
                item = self._queue.get(timeout=0.1)
                if item["type"] == "road_state":
                    batch_road_states.append(item)
                elif item["type"] == "signal_transition":
                    batch_transitions.append(item)
            except queue.Empty:
                pass
                
            now = time.time()
            total_buffered = len(batch_road_states) + len(batch_transitions)
            
            size_trigger = total_buffered >= self.flush_batch_size
            time_trigger = (now - last_flush_time) >= self.flush_interval_seconds
            
            if (size_trigger or time_trigger or not self._running) and total_buffered > 0:
                try:
                    if batch_road_states:
                        self._db.insert_road_states(batch_road_states)
                        self.records_flushed += len(batch_road_states)
                        batch_road_states.clear()
                        
                    if batch_transitions:
                        self._db.insert_signal_transitions(batch_transitions)
                        self.records_flushed += len(batch_transitions)
                        batch_transitions.clear()
                except Exception as e:
                    logger.error(f"Analytics DB flush failed: {e}")
                    self.writer_failures += 1
                    # Keep records in memory for next retry, up to memory limits, 
                    # but if connection is permanently bad, we might never clear them.
                    # We'll just drop them here to prevent unbounded growth in case of bad data.
                    batch_road_states.clear()
                    batch_transitions.clear()
                
                last_flush_time = time.time()
                
        try:
            self._db.close()
        except Exception:
            pass

    @property
    def buffer_size(self) -> int:
        return self._queue.qsize()
