import pytest
from analytics.db import AnalyticsDB
from analytics.reports import get_average_congestion_by_road_hour, get_emergency_preemption_frequency, get_fairness_activation_frequency

@pytest.fixture
def populated_db(tmp_path):
    db_path = str(tmp_path / "reports.db")
    db = AnalyticsDB(db_path)
    db.connect()
    
    # Insert Road States
    # Hour 1: 10:00 (10:00 is 1787652000 roughly, let's use 1600000000)
    ts1 = 1600000000
    db.insert_road_states([
        # Road 1 has green, but lower load than Road 2 -> Fairness cap activated
        {"timestamp": ts1, "road_id": 1, "count": 5, "pce_load": 5.0, "density": 0.2, "queue_length": 5, "avg_waiting_time": 10.0, "congestion_level": 0.5, "road_load_score": 50.0, "signal_state": "GREEN"},
        {"timestamp": ts1, "road_id": 2, "count": 10, "pce_load": 10.0, "density": 0.4, "queue_length": 10, "avg_waiting_time": 20.0, "congestion_level": 0.8, "road_load_score": 80.0, "signal_state": "RED"}
    ])
    
    ts2 = 1600000060 # 1 minute later
    db.insert_road_states([
        {"timestamp": ts2, "road_id": 1, "count": 2, "pce_load": 2.0, "density": 0.1, "queue_length": 2, "avg_waiting_time": 5.0, "congestion_level": 0.3, "road_load_score": 20.0, "signal_state": "RED"},
        {"timestamp": ts2, "road_id": 2, "count": 10, "pce_load": 10.0, "density": 0.4, "queue_length": 10, "avg_waiting_time": 20.0, "congestion_level": 0.6, "road_load_score": 80.0, "signal_state": "GREEN"}
    ])
    
    # Insert Signal Transitions
    db.insert_signal_transitions([
        {"timestamp": ts1, "from_road": 2, "to_road": 1, "reason": "NORMAL_PRIORITY", "fairness_cap_activated": 1},
        {"timestamp": ts1 + 10, "from_road": 1, "to_road": 2, "reason": "EMERGENCY_PREEMPTION", "fairness_cap_activated": 0},
        {"timestamp": ts1 + 20, "from_road": 2, "to_road": 3, "reason": "EMERGENCY_PREEMPTION", "fairness_cap_activated": 0}
    ])
    
    yield db
    db.close()

def test_congestion_by_road_hour(populated_db):
    """Test 16: congestion-by-road/hour report correct."""
    report = get_average_congestion_by_road_hour(populated_db)
    
    # Road 1 avg congestion: (0.5 + 0.3) / 2 = 0.4
    # Road 2 avg congestion: (0.8 + 0.6) / 2 = 0.7
    r1 = next(r for r in report if r['road_id'] == 1)
    r2 = next(r for r in report if r['road_id'] == 2)
    
    assert abs(r1['avg_congestion'] - 0.4) < 0.001
    assert abs(r2['avg_congestion'] - 0.7) < 0.001

def test_emergency_preemption_frequency(populated_db):
    """Test 17: emergency preemption frequency report correct."""
    report = get_emergency_preemption_frequency(populated_db, group_by='hour')
    assert len(report) == 1
    assert report[0]['preemption_count'] == 2

def test_fairness_activation_frequency(populated_db):
    """Test 18: fairness activation frequency correctly defined and reported."""
    report = get_fairness_activation_frequency(populated_db, group_by='hour')
    assert len(report) == 1
    assert report[0]['activation_count'] == 1 # only ts1 had the bypassed road
