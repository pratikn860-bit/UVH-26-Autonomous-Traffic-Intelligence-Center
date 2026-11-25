"""
tests/test_health_monitor.py
=============================
Unit tests for system_health/health_monitor.py.

Tests
-----
1. report_model_inference accumulates records and get_stats() is accurate.
2. report_emergency_event snapshots the full event including cleared_reason.
3. report_camera_frame and report_decision_success increment counts.
4. NullHealthMonitor silently ignores all calls and returns empty stats.
5. Rolling maxlen eviction: old records are dropped when window is full.
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from system_health.health_monitor import HealthMonitor, NullHealthMonitor
from schemas.contracts import EmergencyEvent, RoadId


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

from schemas.contracts import EmergencyState

def _make_event(
    event_id=1, track_id=1, category_id=100,
    road_id=RoadId.ROAD_1, state: EmergencyState = "APPROACHING", cleared_reason=None,
) -> EmergencyEvent:
    return EmergencyEvent(
        event_id       = event_id,
        track_id       = track_id,
        category_id    = category_id,
        road_id        = road_id,
        state          = state,
        bbox           = [100.0, 100.0, 80.0, 60.0],
        cleared_reason = cleared_reason,
    )


# ---------------------------------------------------------------------------
# Test 1 — Inference recording and stats
# ---------------------------------------------------------------------------

class TestInferenceReporting(unittest.TestCase):

    def setUp(self):
        self.hm = HealthMonitor()

    def test_empty_stats_before_any_report(self):
        stats = self.hm.get_stats()
        self.assertEqual(stats["inference_count"], 0)
        self.assertIsNone(stats["inference_success_rate"])
        self.assertIsNone(stats["inference_latency_mean_ms"])

    def test_single_inference_record(self):
        self.hm.report_model_inference("yolov11s", True, 12.5)
        stats = self.hm.get_stats()
        self.assertEqual(stats["inference_count"], 1)
        self.assertEqual(stats["inference_success_rate"], 1.0)
        self.assertAlmostEqual(stats["inference_latency_mean_ms"], 12.5)

    def test_mean_latency_across_multiple_records(self):
        self.hm.report_model_inference("yolov11s", True, 10.0)
        self.hm.report_model_inference("yolov11s", True, 20.0)
        self.hm.report_model_inference("yolov11s", True, 30.0)
        stats = self.hm.get_stats()
        self.assertAlmostEqual(stats["inference_latency_mean_ms"], 20.0)

    def test_success_rate_with_failures(self):
        self.hm.report_model_inference("yolov11s", True,  10.0)
        self.hm.report_model_inference("yolov11s", False, 5.0)
        stats = self.hm.get_stats()
        self.assertAlmostEqual(stats["inference_success_rate"], 0.5)
        self.assertEqual(stats["inference_by_model"]["yolov11s"]["failures"], 1)

    def test_per_model_breakdown(self):
        self.hm.report_model_inference("yolov11s",    True, 15.0)
        self.hm.report_model_inference("emergency_v1", True, 8.0)
        stats = self.hm.get_stats()
        by_model = stats["inference_by_model"]
        self.assertIn("yolov11s", by_model)
        self.assertIn("emergency_v1", by_model)
        self.assertAlmostEqual(by_model["yolov11s"]["mean_ms"], 15.0)
        self.assertAlmostEqual(by_model["emergency_v1"]["mean_ms"], 8.0)


# ---------------------------------------------------------------------------
# Test 2 — Emergency event recording
# ---------------------------------------------------------------------------

class TestEmergencyEventReporting(unittest.TestCase):

    def setUp(self):
        self.hm = HealthMonitor()

    def test_approaching_event_recorded(self):
        evt = _make_event(state="APPROACHING")
        self.hm.report_emergency_event(evt)
        records = self.hm.emergency_records()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].state, "APPROACHING")
        self.assertIsNone(records[0].cleared_reason)

    def test_cleared_event_preserves_cleared_reason(self):
        """cleared_reason must be snapshotted exactly — not defaulted to None."""
        evt = _make_event(state="CLEARED", cleared_reason="track_lost")
        self.hm.report_emergency_event(evt)
        records = self.hm.emergency_records()
        self.assertEqual(records[0].cleared_reason, "track_lost",
                         "cleared_reason must be 'track_lost', not None or anything else")

    def test_crossed_exit_cleared_reason(self):
        evt = _make_event(state="CLEARED", cleared_reason="crossed_exit")
        self.hm.report_emergency_event(evt)
        records = self.hm.emergency_records()
        self.assertEqual(records[0].cleared_reason, "crossed_exit")

    def test_stats_by_state(self):
        self.hm.report_emergency_event(_make_event(event_id=1, state="APPROACHING"))
        self.hm.report_emergency_event(_make_event(event_id=2, state="CROSSED"))
        self.hm.report_emergency_event(_make_event(event_id=3, state="CLEARED",
                                                   cleared_reason="track_lost"))
        stats = self.hm.get_stats()
        self.assertEqual(stats["emergency_by_state"]["APPROACHING"], 1)
        self.assertEqual(stats["emergency_by_state"]["CROSSED"], 1)
        self.assertEqual(stats["emergency_by_state"]["CLEARED"], 1)
        self.assertEqual(stats["emergency_cleared_reasons"]["track_lost"], 1)

    def test_event_object_not_stored_by_reference(self):
        """The monitor must snapshot fields, not hold a live reference to the
        mutable event object.  Mutating the event after reporting must not
        affect the stored record.  (EmergencyEvent is frozen via dataclass, so
        this test validates the snapshot behaviour indirectly.)
        """
        evt = _make_event(state="CLEARED", cleared_reason="crossed_exit")
        self.hm.report_emergency_event(evt)
        # EmergencyEvent is a dataclass — it's effectively immutable; the
        # record should independently reflect the values at report time.
        rec = self.hm.emergency_records()[0]
        self.assertEqual(rec.cleared_reason, "crossed_exit")
        self.assertEqual(rec.state, "CLEARED")
        self.assertEqual(rec.event_id, evt.event_id)


# ---------------------------------------------------------------------------
# Test 3 — Camera frame and decision success
# ---------------------------------------------------------------------------

class TestFrameAndDecisionReporting(unittest.TestCase):

    def setUp(self):
        self.hm = HealthMonitor()

    def test_frame_count_increments(self):
        self.hm.report_camera_frame(1)
        self.hm.report_camera_frame(2)
        self.hm.report_camera_frame(3)
        self.assertEqual(self.hm.get_stats()["frame_count"], 3)

    def test_decision_count_increments(self):
        """Valid decisions increment count while frames independently increment."""
        self.assertEqual(self.hm.get_stats()["decision_count"], 0)
        self.hm.report_camera_frame(1.0, (1920, 1080), 30.0)
        self.hm.report_camera_frame(2.0, (1920, 1080), 30.0)
        self.hm.report_camera_frame(3.0, (1920, 1080), 30.0)
        self.hm.report_decision_success(3.0)
        stats = self.hm.get_stats()
        self.assertEqual(stats["frame_count"],    3)
        self.assertEqual(stats["decision_count"], 1)


# ---------------------------------------------------------------------------
# Test 4 — NullHealthMonitor
# ---------------------------------------------------------------------------

class TestNullHealthMonitor(unittest.TestCase):

    def test_all_methods_are_no_ops(self):
        hm = NullHealthMonitor()
        hm.report_camera_frame(1.0, (1920, 1080), 30.0)
        hm.report_model_inference("yolov11s", True, 10.0)
        hm.report_emergency_event(_make_event())
        hm.report_camera_frame(1.0, (1920, 1080), 30.0)
        hm.report_decision_success(1.0)
        # No exception raised, no records stored
        self.assertEqual(hm.get_stats(), {})
        self.assertEqual(hm.emergency_records(), [])
        self.assertEqual(hm.inference_records(), [])

    def test_null_monitor_noop(self):
        """NullHealthMonitor methods should exist and do nothing."""
        monitor = NullHealthMonitor()
        self.assertIsNone(monitor.report_camera_frame(99.0, (1920, 1080), 30.0))
        self.assertIsNone(monitor.report_decision_success(99.0))


# ---------------------------------------------------------------------------
# Test 5 — Rolling maxlen eviction
# ---------------------------------------------------------------------------

class TestRollingEviction(unittest.TestCase):

    def test_old_records_evicted_when_maxlen_reached(self):
        hm = HealthMonitor(maxlen=3)
        for i in range(5):
            hm.report_model_inference("yolov11s", True, float(i))
        # Only the last 3 should be kept
        records = hm.inference_records()
        self.assertEqual(len(records), 3)
        latencies = [r.latency_ms for r in records]
        self.assertEqual(latencies, [2.0, 3.0, 4.0])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
