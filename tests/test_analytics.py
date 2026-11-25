import pytest
import os
import time
import sqlite3
import threading
from analytics.logger import AnalyticsLogger
from analytics.db import AnalyticsDB
from schemas.contracts import RoadState, RoadId

@pytest.fixture
def temp_db(tmp_path):
    db_file = tmp_path / "test_analytics.db"
    yield str(db_file)
    if db_file.exists():
        db_file.unlink()

def test_sqlite_schema_creation(temp_db):
    """Test 1: SQLite schema creation."""
    db = AnalyticsDB(temp_db)
    db.connect()
    
    # Check tables exist
    cursor = db._conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='road_state_log'")
    assert cursor.fetchone() is not None
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='signal_transition_log'")
    assert cursor.fetchone() is not None
    db.close()

def test_size_triggered_flush(temp_db):
    """Test 4: size-triggered flush & Test 2: road-state buffered enqueue."""
    logger = AnalyticsLogger(temp_db, max_buffer_size=100, flush_batch_size=5, flush_interval_seconds=10.0)
    logger.start()
    
    rs_list = [RoadState(road_id=RoadId.ROAD_1, count=1, pce_load=1.0, density=0.1, queue_length=0, avg_waiting_time=0.0, velocity_avg=1.0, congestion_level=0.1)]
    
    for i in range(6):
        logger.log_road_states(rs_list, timestamp=100.0 + i)
        
    # Give the thread a moment to flush since size is 5
    time.sleep(0.5)
    
    logger.stop()
    
    db = AnalyticsDB(temp_db)
    db.connect()
    rows = db.execute_query("SELECT count(*) as c FROM road_state_log")
    assert rows[0]['c'] == 6
    db.close()

def test_timer_triggered_flush(temp_db):
    """Test 5: timer-triggered flush & Test 3: signal-transition buffered enqueue."""
    logger = AnalyticsLogger(temp_db, max_buffer_size=100, flush_batch_size=50, flush_interval_seconds=0.2)
    logger.start()
    
    logger.log_signal_transition(timestamp=100.0, from_road=1, to_road=2, reason="NORMAL_PRIORITY")
    logger.log_signal_transition(timestamp=101.0, from_road=2, to_road=3, reason="NORMAL_PRIORITY")
    
    # Wait for interval to pass
    time.sleep(0.5)
    logger.stop()
    
    db = AnalyticsDB(temp_db)
    rows = db.execute_query("SELECT count(*) as c FROM signal_transition_log")
    assert rows[0]['c'] == 2
    db.close()

def test_graceful_shutdown_flush(temp_db):
    """Test 6: graceful shutdown flush."""
    logger = AnalyticsLogger(temp_db, max_buffer_size=100, flush_batch_size=50, flush_interval_seconds=10.0)
    logger.start()
    
    logger.log_signal_transition(timestamp=100.0, from_road=1, to_road=2, reason="NORMAL_PRIORITY")
    
    # Shutdown should flush the pending record immediately
    logger.stop()
    
    db = AnalyticsDB(temp_db)
    rows = db.execute_query("SELECT count(*) as c FROM signal_transition_log")
    assert rows[0]['c'] == 1
    db.close()

def test_bounded_buffer_overflow_policy(temp_db):
    """Test 8: bounded analytics buffer & Test 9: buffer overflow policy."""
    logger = AnalyticsLogger(temp_db, max_buffer_size=10, flush_batch_size=50, flush_interval_seconds=10.0)
    
    # We must start it for enqueue to work, but with large flush interval it won't flush yet
    logger.start()
    for i in range(15):
        logger.log_signal_transition(timestamp=100.0 + i, from_road=1, to_road=2, reason="TEST")
        
    assert logger.buffer_size == 10
    assert logger.records_dropped == 5
    assert logger.records_enqueued == 15
    logger.stop()

def test_database_failure_isolation(temp_db):
    """Test 11: database failure isolation."""
    # Write to a read-only or invalid path
    bad_path = "/this/path/does/not/exist/db.sqlite3"
    logger = AnalyticsLogger(bad_path, max_buffer_size=10, flush_batch_size=1, flush_interval_seconds=10.0)
    logger.start()
    
    # The enqueue must not crash the caller
    try:
        logger.log_signal_transition(timestamp=100.0, from_road=1, to_road=2, reason="TEST")
    except Exception as e:
        pytest.fail(f"Enqueue raised an exception: {e}")
        
    time.sleep(0.2)
    assert logger.writer_failures > 0
    logger.stop()

def test_crash_restart_integrity(temp_db, tmp_path):
    """Test 12: crash/restart integrity with a real subprocess."""
    
    script_path = tmp_path / "crash_writer.py"
    safe_db = temp_db.replace("\\", "\\\\")
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    safe_root = project_root.replace("\\", "\\\\")
    script_content = f"""
import time
import sys
import os
sys.path.insert(0, "{safe_root}")
from analytics.logger import AnalyticsLogger
from analytics.db import AnalyticsDB

logger = AnalyticsLogger("{safe_db}", max_buffer_size=10, flush_batch_size=1, flush_interval_seconds=1.0)
logger.start()

# Batch A: Write and wait for flush
logger.log_signal_transition(timestamp=100.0, from_road=1, to_road=2, reason="TEST_CRASH_BATCH_A")

# Wait until flushed
while logger.records_flushed == 0:
    time.sleep(0.01)
    
# Signal parent that Batch A is committed
print("BATCH_A_FLUSHED", flush=True)

# Batch B: Queue but DO NOT let it flush before crash
# We set flush_batch_size to a very high number to prevent size-based flush
logger.flush_batch_size = 1000
logger.flush_interval_seconds = 1000.0

logger.log_signal_transition(timestamp=200.0, from_road=2, to_road=3, reason="TEST_CRASH_BATCH_B")

# Signal parent that Batch B is buffered
print("BATCH_B_BUFFERED", flush=True)

# Sleep forever so parent can forcibly kill us
while True:
    time.sleep(1)
"""
    script_path.write_text(script_content)
    
    import subprocess
    import sys
    
    proc = subprocess.Popen([sys.executable, str(script_path)], stdout=subprocess.PIPE, text=True)
    
    # Wait for child to confirm Batch A is flushed
    line = proc.stdout.readline().strip()
    assert line == "BATCH_A_FLUSHED"
    
    # Wait for child to confirm Batch B is buffered
    line = proc.stdout.readline().strip()
    assert line == "BATCH_B_BUFFERED"
    
    # Forcibly terminate the child process (real crash)
    proc.kill()
    proc.wait()
    
    # Parent reopens SQLite
    db = AnalyticsDB(temp_db)
    
    # Verify Batch A exists
    rows_a = db.execute_query("SELECT * FROM signal_transition_log WHERE reason='TEST_CRASH_BATCH_A'")
    assert len(rows_a) == 1
    
    # Verify Batch B is NOT falsely claimed to survive
    rows_b = db.execute_query("SELECT * FROM signal_transition_log WHERE reason='TEST_CRASH_BATCH_B'")
    assert len(rows_b) == 0
    
    db.close()
    
def test_invalid_record_handling(temp_db):
    """Test 15: invalid record handling."""
    logger = AnalyticsLogger(temp_db, max_buffer_size=10, flush_batch_size=1, flush_interval_seconds=1.0)
    
    # A malformed road state (e.g., None in numeric fields)
    rs_list = [RoadState(road_id=RoadId.ROAD_1, count=1, pce_load=None, density=None, queue_length=0, avg_waiting_time=0.0, velocity_avg=1.0, congestion_level=0.1)]
    
    try:
        logger.log_road_states(rs_list, timestamp=100.0)
    except Exception as e:
        pytest.fail(f"Logger crashed on invalid data: {e}")
