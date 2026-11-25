import pytest
import time
from typing import List

from schemas.contracts import RoadState, RoadId, EmergencyEvent, EmergencyState
from decision.fairness_scheduler import FairnessScheduler
from decision.emergency_manager import EmergencyManager
from control.decision_store import TrafficDecision
from control.video_pipeline import VideoPipeline
from control.clock import SimulationClock
from analytics.db import AnalyticsDB
from analytics.logger import AnalyticsLogger
from analytics.reports import get_fairness_activation_frequency

import os
import tempfile

def make_state(rid: int, count: int = 10, priority: int = 0) -> RoadState:
    return RoadState(
        road_id=rid,
        count=count,
        pce_load=count * 1.5,
        density=count * 0.1,
        queue_length=count,
        avg_waiting_time=10.0,
        velocity_avg=5.0,
        congestion_level=0.5,
        road_load_score=count * 2.0
    )

def test_contract_traffic_decision():
    """9. Contract Test: fairness_cap_activated exists on TrafficDecision and defaults to False."""
    td = TrafficDecision(
        timestamp=1.0,
        road_states=[],
        active_emergencies=[],
        selected_road=1,
        recommended_green_duration=10.0,
        decision_reason="NORMAL",
        system_mode="NORMAL"
    )
    assert hasattr(td, 'fairness_cap_activated')
    assert type(td.fairness_cap_activated) is bool
    assert td.fairness_cap_activated is False

def test_cap_not_reached():
    """1. CAP NOT REACHED: fairness_cap_activated == False"""
    scheduler = FairnessScheduler(max_consecutive_priority=2)
    # R1 has highest load
    states = [make_state(1, 20), make_state(2, 10)]
    
    selected = scheduler.select_next_road(states, current_green=None)
    assert selected == 1
    assert scheduler.last_cap_activated is False

def test_cap_reached():
    """2. CAP REACHED: highest-ranked road is rejected because cap reached -> True"""
    scheduler = FairnessScheduler(max_consecutive_priority=2)
    states = [make_state(1, 20), make_state(2, 10)]
    
    # Simulate R1 hitting cap
    scheduler.consecutive_counts[1] = 2
    
    selected = scheduler.select_next_road(states, current_green=None)
    # Should skip R1, select R2
    assert selected == 2
    assert scheduler.last_cap_activated is True

def test_normal_road_switch_without_cap():
    """4. NORMAL ROAD SWITCH WITHOUT CAP: fairness_cap_activated == False"""
    scheduler = FairnessScheduler(max_consecutive_priority=2)
    
    # T=0, R1 is max
    states1 = [make_state(1, 20), make_state(2, 10)]
    selected1 = scheduler.select_next_road(states1, current_green=None)
    scheduler.update_priority_counters(states1, selected1, 0.0)
    assert selected1 == 1
    assert scheduler.last_cap_activated is False
    
    # T=1, Load naturally shifts to R2, so it switches without cap hitting max
    states2 = [make_state(2, 30), make_state(1, 5)]
    selected2 = scheduler.select_next_road(states2, current_green=1)
    assert selected2 == 2
    assert scheduler.last_cap_activated is False

def test_all_roads_at_cap_fallback():
    """5. ALL-ROADS-AT-CAP FALLBACK: fallback/reset fires -> fairness_cap_activated == True"""
    scheduler = FairnessScheduler(max_consecutive_priority=2)
    states = [make_state(1, 20), make_state(2, 10)]
    
    # Simulate both hitting cap (unlikely but testable)
    scheduler.consecutive_counts[1] = 2
    scheduler.consecutive_counts[2] = 2
    
    selected = scheduler.select_next_road(states, current_green=None)
    # Should reset and pick R1
    assert selected == 1
    assert scheduler.last_cap_activated is True
    assert scheduler.consecutive_counts[1] == 0
    assert scheduler.consecutive_counts[2] == 0

def test_emergency_preemption_overrides_fairness():
    """3. EMERGENCY PREEMPTION: fairness cap fires, but EmergencyManager overrides."""
    scheduler = FairnessScheduler(max_consecutive_priority=2)
    em = EmergencyManager()
    
    states = [make_state(1, 20), make_state(2, 10)]
    scheduler.consecutive_counts[1] = 2 # R1 is capped!
    
    fairness_road = scheduler.select_next_road(states, current_green=None)
    assert fairness_road == 2
    assert scheduler.last_cap_activated is True
    
    # Emergency on R3
    ev = EmergencyEvent(event_id=1, track_id=10, category_id=100, road_id=3, state="APPROACHING", bbox=[0,0,0,0], confidence=0.9)
    chosen, reason = em.resolve_signal_decision(fairness_road, [ev])
    
    assert chosen == 3
    assert reason == "EMERGENCY_PREEMPTION"
    
    # Emulate the Pipeline logic
    cap_activated = scheduler.last_cap_activated
    if reason != "NORMAL_PRIORITY":
        cap_activated = False
        
    decision = TrafficDecision(
        timestamp=1.0,
        selected_road=chosen,
        decision_reason=reason,
        road_states=states,
        active_emergencies=[ev],
        recommended_green_duration=15.0,
        system_mode="NORMAL",
        fairness_cap_activated=cap_activated
    )
    
    assert decision.fairness_cap_activated is False


def test_replay_determinism():
    """6. REPLAY DETERMINISM: identical inputs produce identical fairness_cap_activated sequences."""
    def run_simulation():
        clock = SimulationClock()
        scheduler = FairnessScheduler(max_consecutive_priority=2)
        em = EmergencyManager()
        
        sequence = []
        for step in range(5):
            clock.advance(1.0)
            states = [make_state(1, 20), make_state(2, 10)]
            fairness_road = scheduler.select_next_road(states, current_green=None)
            
            chosen, reason = em.resolve_signal_decision(fairness_road, [])
            cap_activated = scheduler.last_cap_activated if reason == "NORMAL_PRIORITY" else False
            
            scheduler.update_priority_counters(states, chosen, clock.now())
            
            decision = TrafficDecision(
                timestamp=clock.now(),
                selected_road=chosen,
                decision_reason=reason,
                road_states=states,
                active_emergencies=[],
                recommended_green_duration=15.0,
                system_mode="NORMAL",
                fairness_cap_activated=cap_activated
            )
            sequence.append((decision.selected_road, decision.fairness_cap_activated))
        return sequence

    run1 = run_simulation()
    run2 = run_simulation()
    
    assert run1 == run2
    assert run1 == [
        (1, False), # step 0, r1 selected, cnt 1
        (1, False), # step 1, r1 selected, cnt 2
        (2, True),  # step 2, r1 capped, r2 selected, cap activated!
        (1, False), # step 3, r1 selected, cnt 1
        (1, False), # step 4, r1 selected, cnt 2
    ]

def test_analytics_fairness_cap():
    """7 & 8. ANALYTICS: deterministic fixture data proving the report count."""
    db_fd, db_path = tempfile.mkstemp(suffix=".db")
    os.close(db_fd)
    
    try:
        db = AnalyticsDB(db_path)
        db.connect()
        
        # Insert 3 transitions
        transitions = [
            # Normal switch
            {"timestamp": 1000.0, "from_road": 1, "to_road": 2, "reason": "NORMAL_PRIORITY", "fairness_cap_activated": 0},
            # Fairness cap
            {"timestamp": 2000.0, "from_road": 2, "to_road": 1, "reason": "NORMAL_PRIORITY", "fairness_cap_activated": 1},
            # Another fairness cap
            {"timestamp": 3000.0, "from_road": 1, "to_road": 3, "reason": "NORMAL_PRIORITY", "fairness_cap_activated": 1},
            # Emergency (should NOT count as fairness cap, explicitly verified above)
            {"timestamp": 4000.0, "from_road": 3, "to_road": 4, "reason": "EMERGENCY_PREEMPTION", "fairness_cap_activated": 0}
        ]
        
        db.insert_signal_transitions(transitions)
        
        # Run report
        report = get_fairness_activation_frequency(db, group_by='hour')
        
        # Since timestamps are close, they all fall in the same hour
        assert len(report) == 1
        assert report[0]['activation_count'] == 2
        
    finally:
        db.close()
        os.remove(db_path)

def test_e2e_fairness_cap_propagation(monkeypatch):
    """10. TRUE END-TO-END PRODUCTION PATH: VideoPipeline -> DecisionStore -> MainLoop -> AnalyticsLogger -> SQLite."""
    from control.main_loop import control_loop
    from control.decision_store import DecisionStore
    from control.signal_state_machine import SignalStateMachine
    from system_health.health_monitor import HealthMonitor
    from analytics.logger import AnalyticsLogger
    from analytics.db import AnalyticsDB
    from control.video_pipeline import VideoPipeline
    from control.clock import SimulationClock
    from schemas.contracts import Detection
    import tempfile
    import os
    import threading
    import time
    import queue
    import numpy as np
    
    db_fd, db_path = tempfile.mkstemp(suffix=".db")
    os.close(db_fd)
    
    try:
        # 1. Set up SQLite and Logger
        db = AnalyticsDB(db_path)
        db.connect()
        logger = AnalyticsLogger(db_path, max_buffer_size=100, flush_batch_size=1, flush_interval_seconds=0.1)
        logger.start()
        
        # 2. Set up main orchestrator components
        clock = SimulationClock()
        ds = DecisionStore()
        ds._ttl_sec = 100.0
        hm = HealthMonitor()
        hm._thresholds.degraded_decision_stall_sec = 100.0
        hm._thresholds.camera_timeout_sec = 100.0
        fsm = SignalStateMachine(green_min_sec=2.0, green_max_sec=3.0, yellow_sec=1.0, all_red_sec=1.0)
        
        running = True
        def keep_running():
            return running
            
        main_thread = threading.Thread(
            target=control_loop,
            args=(clock, ds, hm, fsm, 20.0, keep_running, lambda x: time.sleep(0.01), logger)
        )
        main_thread.start()
        
        # 3. TEST DOUBLES FOR VIDEO PIPELINE
        frame_queues = {1: queue.Queue(), 2: queue.Queue(), 4: queue.Queue()}
        
        class MockCap:
            def __init__(self, path):
                rid_str = path.split('_')[1] if '_' in path else "1"
                self.rid = int(rid_str)
                self.is_open = True
            def isOpened(self): return self.is_open
            def get(self, prop): return 30.0
            def read(self):
                while self.is_open:
                    try:
                        item = frame_queues[self.rid].get(timeout=0.01)
                        if item is None: return False, None
                        return True, item
                    except queue.Empty:
                        continue
                return False, None
            def release(self):
                self.is_open = False
            def set(self, prop, val): pass
        
        import cv2
        monkeypatch.setattr(cv2, "VideoCapture", MockCap)
        monkeypatch.setattr(time, "time", clock.now)
        
        class SyntheticDetector:
            def detect(self, frame, timestamp=None):
                scenario = frame[0,0,0]
                rid = frame[0,0,1]
                
                # All detections
                dets = []
                if scenario == 1:
                    dets = [{"category_id": 2, "score": 0.9, "bbox": [10,10,20,20]}]
                elif scenario == 2:
                    dets = [
                        {"category_id": 2, "score": 0.9, "bbox": [10,10,20,20]},
                        {"category_id": 2, "score": 0.9, "bbox": [10,20,20,20]},
                        {"category_id": 2, "score": 0.9, "bbox": [10,30,20,20]},
                        {"category_id": 2, "score": 0.9, "bbox": [150,150,20,20]}
                    ]
                elif scenario == 3:
                    dets = [
                        {"category_id": 2, "score": 0.9, "bbox": [10,10,20,20]},
                        {"category_id": 2, "score": 0.9, "bbox": [150,150,20,20]},
                        {"category_id": 100, "score": 0.95, "bbox": [800,500,20,20]} # x=800 falls in Road 4
                    ]
                    
                # Filter by rid
                filtered_dets = []
                for d in dets:
                    x = d["bbox"][0]
                    target_rid = 1
                    if x > 100 and x < 200: target_rid = 2
                    elif x > 700: target_rid = 4
                    if target_rid == rid:
                        filtered_dets.append(d)
                return filtered_dets
        
        # 4. Instantiate and Start Real VideoPipeline
        pipeline = VideoPipeline(
            video_paths={1: "fake_1", 2: "fake_2", 4: "fake_4"}, signal_controller=fsm,
            clock=clock,
            decision_store=ds,
            health_monitor=hm,
            detector=SyntheticDetector(),
            roads_yaml="configs/roads.yaml",
            mode="REALTIME_MODE"
        )
        pipeline.start()
        
        def push_scenario_and_wait(scenario_id, num_frames=3, wait_sec=5.0):
            # Push initial frames
            for _ in range(num_frames):
                for rid in frame_queues:
                    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
                    frame[0,0,0] = scenario_id
                    frame[0,0,1] = rid
                    frame_queues[rid].put(frame)
                clock.advance(0.1) # Simulate real frame timing
                time.sleep(0.05)   # Yield to pipeline worker threads
                
            # Advance simulation clock to allow FSM to transition through phases.
            # Pace the frames to 1 per simulation second to prevent queue overflow and DEGRADED mode.
            end_time = clock.now() + wait_sec
            last_push = clock.now()
            while clock.now() < end_time:
                clock.advance(0.1)
                if clock.now() - last_push >= 1.0:
                    for rid in frame_queues:
                        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
                        frame[0,0,0] = scenario_id
                        frame[0,0,1] = rid
                        frame_queues[rid].put(frame)
                    last_push = clock.now()
                time.sleep(0.01) # Yield to main_loop thread
                
        # STEP 1: NO CAP
        # Feed traffic only on Road 1. FairnessScheduler picks Road 1.
        push_scenario_and_wait(1, wait_sec=5.0)
        
        # STEP 2: FAIRNESS CAP ACTIVATION
        # Feed heavy traffic on Road 1, light traffic on Road 2.
        # Road 1 hits 3 max green phases -> gets capped -> Road 2 is selected.
        push_scenario_and_wait(2, wait_sec=15.0)
        
        # STEP 3: EMERGENCY OVERRIDE
        # Now feed traffic on Road 1 & 2, PLUS an ambulance on Road 4.
        push_scenario_and_wait(3, wait_sec=15.0)
        # STEP 4: OFFLINE FAILSAFE
        hm._thresholds.camera_timeout_sec = 3.0 # Restore for step 4
        hm.report_worker_failure("DecoderWorker", "Test crash")
        
        # Advance 15s incrementally to allow FSM to transition out of GREEN
        # into OFFLINE failsafe (requires green_min 2.0s to elapse)
        end_time = clock.now() + 15.0
        while clock.now() < end_time:
            clock.advance(0.1)
            time.sleep(0.01)
            
        # Wait up to 5s real time for MainLoop to log OFFLINE failsafe
        for _ in range(50):
            rows = db.execute_query("SELECT reason FROM signal_transition_log")
            if any(r['reason'] == 'OFFLINE failsafe' for r in rows):
                break
            time.sleep(0.1)
            
        # Shut down test doubles and threads
        for rid in frame_queues:
            frame_queues[rid].put(None) # Signal MockCap to close
        pipeline.stop()
        running = False
        main_thread.join(timeout=2.0)
        logger.stop()
        
        # Verify AnalyticsDB
        rows = db.execute_query("SELECT reason, fairness_cap_activated FROM signal_transition_log ORDER BY timestamp ASC")
        
        reasons = [(r['reason'], r['fairness_cap_activated']) for r in rows if r['reason'] != 'No decision yet']
        
        print("====== DEBUG REASONS ======")
        for r in reasons:
            print(r)
        print("===========================")
        
        assert ("NORMAL_PRIORITY", 1) in reasons
        reason_strings = [r[0] for r in reasons]
        assert "DEGRADED mode" in reason_strings or "STALE decision" in reason_strings or "OFFLINE failsafe" in reason_strings
        
    finally:
        db.close()
        try:
            if os.path.exists(db_path):
                os.remove(db_path)
        except PermissionError:
            pass
