"""
analytics/db.py
===============
SQLite storage abstraction for Phase 10 historical traffic analytics.
"""

import sqlite3
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

class AnalyticsDB:
    """
    Storage abstraction for historical analytics.
    Currently backed by SQLite.
    
    Future Migration Strategy to PostgreSQL / TimescaleDB:
    ------------------------------------------------------
    - Schema: The existing tables (road_state_log, signal_transition_log) map directly 
      to TimescaleDB hyper-tables.
    - Partitioning: The 'timestamp' column serves as the time-partitioning key.
    - Connection Pooling: SQLite uses a single thread-local connection here; Postgres 
      would require a pool (e.g., asyncpg or psycopg pool) for the background writer.
    - Batch Writes: `executemany` directly translates to Postgres `executemany` or `COPY`.
    - Multi-junction: Adding a `junction_id` column would act as the tenant key.
    """
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._conn = None
        
    def connect(self):
        """Establish connection (must be called from the thread performing writes)."""
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path)
            self._create_schema()
            
    def _create_schema(self):
        """Create tables and indexes if they do not exist."""
        cursor = self._conn.cursor()
        
        # RoadState Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS road_state_log (
                timestamp REAL NOT NULL,
                road_id INTEGER NOT NULL,
                count INTEGER NOT NULL,
                pce_load REAL NOT NULL,
                density REAL NOT NULL,
                queue_length INTEGER NOT NULL,
                avg_waiting_time REAL NOT NULL,
                congestion_level REAL NOT NULL,
                road_load_score REAL NOT NULL,
                signal_state TEXT NOT NULL
            )
        ''')
        
        # Signal Transition Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS signal_transition_log (
                timestamp REAL NOT NULL,
                from_road INTEGER,
                to_road INTEGER,
                reason TEXT NOT NULL,
                fairness_cap_activated INTEGER NOT NULL DEFAULT 0
            )
        ''')
        
        # Indexes
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_road_state_ts ON road_state_log(timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_road_state_road_ts ON road_state_log(road_id, timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_signal_trans_ts ON signal_transition_log(timestamp)')
        
        self._conn.commit()
        
    def insert_road_states(self, records: List[Dict[str, Any]]):
        """Batch insert road states."""
        if not self._conn:
            return
            
        cursor = self._conn.cursor()
        cursor.executemany('''
            INSERT INTO road_state_log (
                timestamp, road_id, count, pce_load, density, queue_length, 
                avg_waiting_time, congestion_level, road_load_score, signal_state
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', [
            (
                r['timestamp'], r['road_id'], r['count'], r['pce_load'], 
                r['density'], r['queue_length'], r['avg_waiting_time'], 
                r['congestion_level'], r['road_load_score'], r['signal_state']
            )
            for r in records
        ])
        self._conn.commit()
        
    def insert_signal_transitions(self, records: List[Dict[str, Any]]):
        """Batch insert signal transitions."""
        if not self._conn:
            return
            
        cursor = self._conn.cursor()
        cursor.executemany('''
            INSERT INTO signal_transition_log (
                timestamp, from_road, to_road, reason, fairness_cap_activated
            ) VALUES (?, ?, ?, ?, ?)
        ''', [
            (r['timestamp'], r['from_road'], r['to_road'], r['reason'], r.get('fairness_cap_activated', 0))
            for r in records
        ])
        self._conn.commit()
        
    def execute_query(self, query: str, params: tuple = ()) -> List[sqlite3.Row]:
        """Execute a read-only query and return rows."""
        if not self._conn:
            self.connect()
            
        self._conn.row_factory = sqlite3.Row
        cursor = self._conn.cursor()
        cursor.execute(query, params)
        return cursor.fetchall()

    def close(self):
        """Close the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None
