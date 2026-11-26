"""
tests/test_step12_emergency_preemption_integration.py
====================================================
Step 12 real ONNX + uploads/road4.mp4 integration verification and
safety-interlocked emergency preemption lifecycle test.
"""
from __future__ import annotations

import os
import sys

import cv2
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from control.clock import SimulationClock
from control.signal_state_machine import ALL_RED_CLEARANCE, GREEN, SignalStateMachine, YELLOW
from decision.emergency_manager import EmergencyManager
from detection.factory import create_detector
from schemas.contracts import Detection
from tracking.emergency_tracker import EmergencyTracker


def test_real_onnx_road4_ambulance_confirmation_and_safe_preemption_lifecycle():
    """Run actual Emergency ONNX on Road 4 frames 440..535, confirm ambulance (100),
    and drive SignalStateMachine through YELLOW (>=3.0s) -> ALL-RED (>=2.0s) -> GREEN(4) -> recovery.
    """
    with open("configs/models.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    detector = create_detector("dual_inference", cfg)

    cap = cv2.VideoCapture("uploads/road4.mp4")
    assert cap.isOpened()

    clock = SimulationClock(0.0)
    tracker = EmergencyTracker(road_id=4)
    mgr = EmergencyManager()
    fsm = SignalStateMachine(15.0, 15.0, 30.0, 3.0, 2.0, initial_road=1)

    confirmed_evt = None
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx < 440:
                continue
            if frame_idx > 535:
                break
            raw_dets = detector.detect(frame, road_id=4, skip_traffic=True)
            dets = [
                Detection(bbox=d["bbox"], score=float(d["score"]), category_id=int(d["category_id"]), source=d.get("source", "emergency_v1"))
                for d in raw_dets
                if d.get("category_id", 0) >= 100
            ]
            clock.advance(1.0 / 60.0)
            evts = tracker.update(dets, timestamp=clock.now())
            for e in evts:
                if e.state == "APPROACHING" and confirmed_evt is None:
                    confirmed_evt = e
                    break
            if confirmed_evt is not None:
                break
    finally:
        cap.release()

    assert confirmed_evt is not None, "Road 4 ambulance was not confirmed from real ONNX inference"
    assert confirmed_evt.category_id == 100
    assert confirmed_evt.road_id == 4

    # Drive SignalStateMachine preemption with Step 10C latch protection
    chosen, reason = mgr.resolve_signal_decision(fairness_pick=2, active_emergency_events=[confirmed_evt])
    assert (chosen, reason) == (4, "EMERGENCY_PREEMPTION")
    assert fsm.request_transition(chosen, now=clock.now(), reason=reason) is True
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == YELLOW and fsm._next_road == 4 and fsm.emergency_preemption_latched is True

    # Normal priority cannot cancel latched YELLOW
    assert fsm.request_transition(2, now=clock.now(), reason="NORMAL_PRIORITY") is False
    clock.advance(2.9)
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == YELLOW  # Minimum 3.0s enforced

    clock.advance(0.15)
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == ALL_RED_CLEARANCE and fsm._next_road == 4

    clock.advance(1.9)
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == ALL_RED_CLEARANCE  # Minimum 2.0s enforced

    clock.advance(0.15)
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == GREEN and fsm.active_road == 4
    assert fsm._current_phase_is_emergency is True
    assert fsm.emergency_preemption_latched is False

    # Post-emergency recovery back to fairness pick (Road 2)
    assert fsm.request_transition(2, now=clock.now(), reason="NORMAL_PRIORITY") is True
    clock.advance(15.0)
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == YELLOW and fsm._next_road == 2
    clock.advance(3.0)
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == ALL_RED_CLEARANCE
    clock.advance(2.0)
    fsm.tick(clock.now(), "NORMAL")
    assert fsm.state == GREEN and fsm.active_road == 2
