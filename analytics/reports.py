"""
analytics/reports.py
====================
Report generation for Phase 10 Analytics.
Reads from SQLite to produce historical analytics on congestion, preemptions, and fairness.
"""

from typing import List, Dict, Any
from analytics.db import AnalyticsDB

def get_average_congestion_by_road_hour(db: AnalyticsDB) -> List[Dict[str, Any]]:
    """
    Returns average congestion level grouped by hour and road.
    Output: [{'hour': '2026-08-25 10:00:00', 'road_id': 1, 'avg_congestion': 0.75}, ...]
    """
    query = '''
        SELECT 
            strftime('%Y-%m-%d %H:00:00', datetime(timestamp, 'unixepoch')) as hour,
            road_id,
            AVG(congestion_level) as avg_congestion
        FROM road_state_log
        GROUP BY hour, road_id
        ORDER BY hour ASC, road_id ASC
    '''
    rows = db.execute_query(query)
    return [
        {
            'hour': row['hour'],
            'road_id': row['road_id'],
            'avg_congestion': row['avg_congestion']
        }
        for row in rows
    ]

def get_emergency_preemption_frequency(db: AnalyticsDB, group_by: str = 'hour') -> List[Dict[str, Any]]:
    """
    Returns the count of EMERGENCY_PREEMPTION events grouped by time period.
    """
    format_str = '%Y-%m-%d %H:00:00' if group_by == 'hour' else '%Y-%m-%d'
    query = f'''
        SELECT 
            strftime('{format_str}', datetime(timestamp, 'unixepoch')) as period,
            COUNT(*) as preemption_count
        FROM signal_transition_log
        WHERE reason = 'EMERGENCY_PREEMPTION'
        GROUP BY period
        ORDER BY period ASC
    '''
    rows = db.execute_query(query)
    return [
        {
            'period': row['period'],
            'preemption_count': row['preemption_count']
        }
        for row in rows
    ]

def get_fairness_activation_frequency(db: AnalyticsDB, group_by: str = 'hour') -> List[Dict[str, Any]]:
    """
    Returns the frequency of fairness scheduler interventions.
    
    A fairness activation is strictly derived from the propagated boolean flag.
    """
    format_str = '%Y-%m-%d %H:00:00' if group_by == 'hour' else '%Y-%m-%d'
    
    query = f'''
        SELECT 
            strftime('{format_str}', datetime(timestamp, 'unixepoch')) as period,
            COUNT(*) as activation_count
        FROM signal_transition_log
        WHERE fairness_cap_activated = 1
        GROUP BY period
        ORDER BY period ASC
    '''
    rows = db.execute_query(query)
    return [
        {
            'period': row['period'],
            'activation_count': row['activation_count']
        }
        for row in rows
    ]
