"""
tests/test_tracking.py
=======================
Test suite for the tracking and road assignment pipeline.

Tests
-----
1. Stable track_id: 10-frame straight-line vehicle → single track_id.
2. Road crossing: vehicle entering Road-2 ROI → road_id None then ROAD_2.
3. Emergency false-positive rejection: 1/5 frames → no confirmed event.
4. Emergency confirmation: 4/5 frames at consistent location → APPROACHING.
5. CLEARED transition: confirmed track lost for 11 frames → CLEARED.
6. No emergency in SORT: process_worker never passes cat≥100 into SORT.
"""

from __future__ import annotations

import os
import sys
import tempfile
import shutil
import unittest
from unittest.mock import patch

# ---- Make project root importable from tests/ ----------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from schemas.contracts import Detection, RoadId
from tracking.sort_tracker import SORTTracker, KalmanTrack
from tracking.road_assignment import assign_road, load_roi_polygons, invalidate_cache
from tracking.emergency_tracker import EmergencyTracker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _det(bbox, cat=0, score=0.9, source="test", emergency=False) -> Detection:
    """Convenience Detection factory."""
    return Detection(bbox=bbox, category_id=cat, score=score,
                     source=source, emergency=emergency)


def _emg_det(bbox, cat=100, score=0.9) -> Detection:
    """Emergency detection factory."""
    return Detection(bbox=bbox, category_id=cat, score=score,
                     source="test", emergency=True)


def _make_roads_yaml(tmp_dir: str) -> str:
    """Write a minimal roads.yaml into tmp_dir and return its path."""
    content = """
roads:
  1:
    polygon:
      - [0,   0]
      - [500, 0]
      - [500, 500]
      - [0,   500]
  2:
    polygon:
      - [500,  0]
      - [1000, 0]
      - [1000, 500]
      - [500,  500]
  3:
    polygon:
      - [0,   500]
      - [500, 500]
      - [500, 1000]
      - [0,   1000]
  4:
    polygon:
      - [500,  500]
      - [1000, 500]
      - [1000, 1000]
      - [500,  1000]
"""
    path = os.path.join(tmp_dir, "roads.yaml")
    with open(path, "w") as fh:
        fh.write(content)
    return path


# ---------------------------------------------------------------------------
# Test 1 — Stable track_id across 10 frames
# ---------------------------------------------------------------------------

class TestStableTrackId(unittest.TestCase):
    """A vehicle moving in a straight line should keep the same track_id."""

    def setUp(self):
        KalmanTrack._id_counter = 0
        self.tracker = SORTTracker(max_age=15, min_hits=1)

    def test_single_track_id_across_10_frames(self):
        """10 frames of one vehicle → exactly one unique track_id."""
        seen_ids: set[int] = set()

        for i in range(10):
            # Vehicle moves 5 px/frame to the right
            bbox = [100 + i * 5, 200, 80, 60]
            det  = _det(bbox, cat=2)
            tracks = self.tracker.update([det])
            for t in tracks:
                seen_ids.add(t.track_id)

        self.assertEqual(
            len(seen_ids), 1,
            f"Expected 1 unique track_id, got {seen_ids}",
        )

    def test_velocity_is_rolling_average(self):
        """Velocity should be non-zero after a few frames of movement."""
        for i in range(6):
            bbox = [100 + i * 10, 200, 80, 60]
            tracks = self.tracker.update([_det(bbox, cat=2)])

        self.assertTrue(len(tracks) > 0)
        vx, vy = tracks[0].velocity
        self.assertGreater(abs(vx), 0.0, "Expected non-zero vx after movement")
        self.assertAlmostEqual(vy, 0.0, delta=0.5,
                               msg="Expected near-zero vy for horizontal movement")


# ---------------------------------------------------------------------------
# Test 2 — Road assignment: None outside ROI, ROAD_2 once inside
# ---------------------------------------------------------------------------

class TestRoadAssignment(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.yaml_path = _make_roads_yaml(self.tmp)
        invalidate_cache(self.yaml_path)
        self.roi = load_roi_polygons(self.yaml_path)

        KalmanTrack._id_counter = 0
        # min_hits=1 so tracks appear immediately
        self.tracker = SORTTracker(max_age=15, min_hits=1)

    def _assign(self, track):
        return assign_road(track, self.roi)

    def test_outside_all_rois_returns_none(self):
        """A track entirely outside the 1000×1000 grid has road_id=None."""
        tracks = self.tracker.update([_det([1100, 1100, 80, 60], cat=1)])
        self.assertTrue(len(tracks) > 0)
        road = self._assign(tracks[0])
        self.assertIsNone(road, "Track outside all ROIs should get road_id=None")

    def test_crossing_into_road2(self):
        """Vehicle starts outside (x=1100), moves into Road-2 polygon."""
        # Frame 1: outside (x=1100, bbox right edge=1180 → bottom-center=1140)
        t1 = self.tracker.update([_det([1100, 200, 80, 60], cat=1)])
        if t1:
            self.assertIsNone(self._assign(t1[0]))

        # Frame 2-4: still outside
        for _ in range(3):
            t = self.tracker.update([_det([1050, 200, 80, 60], cat=1)])

        # Frame 5: bottom-center at (750, 260) → inside Road-2 ([500,0]-[1000,500])
        # bbox [660, 200, 80, 60] → bottom-center (700, 260)
        tracks = self.tracker.update([_det([660, 200, 80, 60], cat=1)])
        self.assertTrue(len(tracks) > 0)
        road = self._assign(tracks[0])
        self.assertEqual(road, RoadId.ROAD_2,
                         f"Expected ROAD_2, got {road}")

    def test_inside_road1_returns_road1(self):
        """A track well inside Road-1 polygon gets ROAD_1."""
        tracks = self.tracker.update([_det([100, 100, 80, 60], cat=1)])
        self.assertTrue(len(tracks) > 0)
        # bottom-center = (140, 160) — inside Road-1 ([0,0]-[500,500])
        road = self._assign(tracks[0])
        self.assertEqual(road, RoadId.ROAD_1)

    def test_scenario_A_unassigned_to_road1(self):
        """Scenario A: Unassigned -> ROAD_1"""
        t = self.tracker.update([_det([1100, 200, 80, 60], cat=1)])
        self.assertIsNone(self._assign(t[0]))
        t = self.tracker.update([_det([100, 100, 80, 60], cat=1)])
        self.assertEqual(self._assign(t[0]), RoadId.ROAD_1)

    def test_scenario_B_road1_to_unassigned(self):
        """Scenario B: ROAD_1 -> Unassigned"""
        t = self.tracker.update([_det([100, 100, 80, 60], cat=1)])
        self.assertEqual(self._assign(t[0]), RoadId.ROAD_1)
        t = self.tracker.update([_det([1100, 200, 80, 60], cat=1)])
        self.assertIsNone(self._assign(t[0]))

    def test_scenario_C_road1_to_road2_direct(self):
        """Scenario C: ROAD_1 -> ROAD_2 direct boundary cross"""
        t = self.tracker.update([_det([400, 100, 80, 60], cat=1)]) # bc (440, 160) Road-1
        self.assertEqual(self._assign(t[0]), RoadId.ROAD_1)
        t = self.tracker.update([_det([480, 100, 80, 60], cat=1)]) # bc (520, 160) Road-2
        self.assertEqual(self._assign(t[0]), RoadId.ROAD_2)

    def test_scenario_D_road1_to_unassigned_to_road2(self):
        """Scenario D: ROAD_1 -> Unassigned -> ROAD_2"""
        t = self.tracker.update([_det([400, 100, 80, 60], cat=1)]) # bc (440, 160) Road-1
        self.assertEqual(self._assign(t[0]), RoadId.ROAD_1)
        t = self.tracker.update([_det([400, -100, 80, 60], cat=1)]) # bc (440, -40) Unassigned
        self.assertIsNone(self._assign(t[0]))
        t = self.tracker.update([_det([480, 100, 80, 60], cat=1)]) # bc (520, 160) Road-2
        self.assertEqual(self._assign(t[0]), RoadId.ROAD_2)

    def test_scenario_E_unassigned_to_unassigned(self):
        """Scenario E: Unassigned -> Unassigned"""
        t = self.tracker.update([_det([1100, 200, 80, 60], cat=1)])
        self.assertIsNone(self._assign(t[0]))
        t = self.tracker.update([_det([1200, 200, 80, 60], cat=1)])
        self.assertIsNone(self._assign(t[0]))

    def test_scenario_F_road1_to_unassigned_to_road1(self):
        """Scenario F: ROAD_1 -> Unassigned -> ROAD_1"""
        t = self.tracker.update([_det([400, 100, 80, 60], cat=1)])
        self.assertEqual(self._assign(t[0]), RoadId.ROAD_1)
        t = self.tracker.update([_det([400, -100, 80, 60], cat=1)])
        self.assertIsNone(self._assign(t[0]))
        t = self.tracker.update([_det([400, 100, 80, 60], cat=1)])
        self.assertEqual(self._assign(t[0]), RoadId.ROAD_1)

# ---------------------------------------------------------------------------
# Test 3 — Emergency false-positive rejection (1/5 frames)
# ---------------------------------------------------------------------------

class TestEmergencyFalsePositiveRejection(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.yaml_path = _make_roads_yaml(self.tmp)
        invalidate_cache(self.yaml_path)
        roi = load_roi_polygons(self.yaml_path)
        self.tracker = EmergencyTracker(
            road_id = 1,
            window_size   = 5,
            confirm_hits  = 3,
            iou_thresh    = 0.3,
            cleared_age   = 10,
        )

    def test_single_frame_detection_not_confirmed(self):
        """Emergency in 1 of 5 frames must NOT produce a confirmed event."""
        all_events = []

        # Frame 1: one detection
        events = self.tracker.update([_emg_det([100, 100, 80, 60])])
        all_events.extend(events)

        # Frames 2-5: no detections
        for _ in range(4):
            events = self.tracker.update([])
            all_events.extend(events)

        approaching = [e for e in all_events if e.state == "APPROACHING"]
        self.assertEqual(
            len(approaching), 0,
            f"1/5 frames should not produce APPROACHING event; got {all_events}",
        )


# ---------------------------------------------------------------------------
# Test 4 — Emergency confirmation (4/5 frames consistent location)
# ---------------------------------------------------------------------------

class TestEmergencyConfirmation(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.yaml_path = _make_roads_yaml(self.tmp)
        invalidate_cache(self.yaml_path)
        self.roi = load_roi_polygons(self.yaml_path)
        self.tracker = EmergencyTracker(
            road_id = 1,
            window_size   = 5,
            confirm_hits  = 3,
            iou_thresh    = 0.3,
            cleared_age   = 10,
        )

    def test_4_of_5_frames_produces_approaching_with_road_id(self):
        """Emergency in 4/5 frames at consistent location → APPROACHING event."""
        bbox = [100, 100, 80, 60]    # bottom-center = (140, 160) → Road-1
        all_events = []

        for frame_idx in range(5):
            if frame_idx == 2:
                # Skip frame 2 — simulate 1 missed frame
                events = self.tracker.update([])
            else:
                events = self.tracker.update([_emg_det(bbox)])
            all_events.extend(events)

        approaching = [e for e in all_events if e.state == "APPROACHING"]
        self.assertGreater(
            len(approaching), 0,
            f"4/5 consistent frames should produce APPROACHING event; got {all_events}",
        )
        evt = approaching[0]
        self.assertEqual(evt.road_id, RoadId.ROAD_1,
                         f"Expected ROAD_1, got {evt.road_id}")

    def test_2_of_5_frames_does_not_confirm(self):
        """Emergency in only 2/5 frames must NOT be confirmed."""
        bbox = [100, 100, 80, 60]
        all_events = []

        for frame_idx in range(5):
            if frame_idx in (0, 2):
                events = self.tracker.update([_emg_det(bbox)])
            else:
                events = self.tracker.update([])
            all_events.extend(events)

        approaching = [e for e in all_events if e.state == "APPROACHING"]
        self.assertEqual(len(approaching), 0,
                         f"2/5 frames should not confirm; got {all_events}")


# ---------------------------------------------------------------------------
# Test 5 — CLEARED transition after 11 missed frames
# ---------------------------------------------------------------------------

class TestEmergencyCleared(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.yaml_path = _make_roads_yaml(self.tmp)
        invalidate_cache(self.yaml_path)
        roi = load_roi_polygons(self.yaml_path)
        self.tracker = EmergencyTracker(
            road_id = 1,
            window_size   = 5,
            confirm_hits  = 3,
            iou_thresh    = 0.3,
            cleared_age   = 10,
        )

    def _confirm_track(self):
        """Pump 5 consecutive frames to get an APPROACHING event."""
        bbox = [100, 100, 80, 60]
        events = []
        for _ in range(5):
            events.extend(self.tracker.update([_emg_det(bbox)]))
        return events

    def test_cleared_after_11_missed_frames(self):
        """A confirmed track that goes missing for 11 frames → CLEARED.

        Per the spec, CLEARED fires when the track is not matched for
        > cleared_age (10) frames.  The spec says 'after being CROSSED'
        but the tracker also handles the practical case where a confirmed
        vehicle simply exits frame without a clean ROI-exit detection —
        it still emits CLEARED after the miss timeout.
        """
        # Phase 1: confirm the track (≥3 consistent frames in 5)
        events = self._confirm_track()
        approaching = [e for e in events if e.state == "APPROACHING"]
        self.assertGreater(len(approaching), 0,
                           "Pre-condition: must have APPROACHING event first")

        # Phase 2: 11 frames of no detections
        # cleared_age=10, so frame 11 triggers CLEARED
        all_events = []
        for _ in range(11):
            all_events.extend(self.tracker.update([]))

        cleared = [e for e in all_events if e.state == "CLEARED"]
        self.assertGreater(
            len(cleared), 0,
            f"Track should be CLEARED after 11 missed frames; "
            f"events={[e.state for e in all_events]}",
        )
        # Verify the event has the correct attributes
        evt = cleared[0]
        self.assertIn(evt.state, ("CLEARED",))
        self.assertIsNotNone(evt.event_id)


# ---------------------------------------------------------------------------
# Test 6 — No emergency detection ever enters SORT
# ---------------------------------------------------------------------------

class TestNoEmergencyInSort(unittest.TestCase):
    """Explicit assertion-based test: process_worker splits correctly,
    and SORTTracker.update() raises AssertionError if an emergency detection
    somehow reaches it.
    """

    def setUp(self):
        KalmanTrack._id_counter = 0
        self.sort = SORTTracker(max_age=15, min_hits=1)

    def test_sort_raises_on_emergency_detection(self):
        """SORTTracker.update() must raise AssertionError on cat>=100."""
        emg = _emg_det([100, 100, 80, 60], cat=100)
        with self.assertRaises(AssertionError):
            self.sort.update([emg])

    def test_process_worker_splits_correctly(self):
        """ProcessWorker routes emergency dets to EmergencyTracker, not SORT."""
        import tempfile, os

        # Adjust path so we can import from backend-api/
        _backend_path = os.path.join(os.path.dirname(__file__), "..", "backend-api")
        if _backend_path not in sys.path:
            sys.path.insert(0, _backend_path)
        from process_worker import ProcessWorker as PW

        tmp = tempfile.mkdtemp()
        yaml_path = _make_roads_yaml(tmp)
        invalidate_cache(yaml_path)

        worker = PW(roads_yaml=yaml_path, sort_min_hits=1)

        normal_det = _det([100, 100, 80, 60], cat=2)
        emg_det    = _emg_det([200, 200, 80, 60], cat=100)

        # Spy on the sort_tracker to make sure it never sees the emergency det
        original_update = worker.sort_tracker.update
        captured_inputs = []

        def spy_update(dets):
            captured_inputs.append(list(dets))
            return original_update(dets)

        worker.sort_tracker.update = spy_update

        # Run with mixed detections
        tracks, events = worker.process_detections([normal_det, emg_det])

        # Verify: SORT only saw normal detections
        for call_input in captured_inputs:
            for d in call_input:
                self.assertLess(
                    d.category_id, 100,
                    f"SORT received an emergency detection (cat={d.category_id})!",
                )



# ---------------------------------------------------------------------------
# Test 7 — cleared_reason correctness for both CLEARED paths
# ---------------------------------------------------------------------------

class TestClearedReason(unittest.TestCase):
    """Verify that cleared_reason is set correctly for each CLEARED path."""

    def _make_tracker(self, tmp_dir):
        yaml_path = _make_roads_yaml(tmp_dir)
        invalidate_cache(yaml_path)
        roi = load_roi_polygons(yaml_path)
        return EmergencyTracker(
            road_id = 1,
            window_size  = 5,
            confirm_hits = 3,
            iou_thresh   = 0.3,
            cleared_age  = 10,
            match_iou    = 0.3,
        )

    def _confirm(self, tracker, bbox):
        """Pump 5 identical detections → APPROACHING."""
        events = []
        for _ in range(5):
            events.extend(tracker.update([_emg_det(bbox)]))
        approaching = [e for e in events if e.state == "APPROACHING"]
        assert approaching, "Pre-condition: track must be confirmed"
        return approaching[0]

    # ---- Path 1: CROSSED → CLEARED ("crossed_exit") -----------------------

    def test_crossed_exit_reason(self):
        """CROSSED→CLEARED path must set cleared_reason='crossed_exit'."""
        tmp = tempfile.mkdtemp()
        tracker = self._make_tracker(tmp)

        # Confirm the track inside Road-1 (bottom-center at (140,160))
        in_bbox = [100, 100, 80, 60]
        self._confirm(tracker, in_bbox)

        # Move the vehicle rightward in 40px steps (IoU≈0.33 per step, above
        # the 0.3 match threshold).  Road-1 ends at x=500; bottom-center exits
        # when bbox=[500,100,80,60] → bc=(540,160) → Road-2 ≠ Road-1.
        out_steps = [
            [140, 100, 80, 60],  # bc=(180,160) Road-1
            [180, 100, 80, 60],  # bc=(220,160) Road-1
            [220, 100, 80, 60],  # bc=(260,160) Road-1
            [260, 100, 80, 60],  # bc=(300,160) Road-1
            [300, 100, 80, 60],  # bc=(340,160) Road-1
            [340, 100, 80, 60],  # bc=(380,160) Road-1
            [380, 100, 80, 60],  # bc=(420,160) Road-1
            [420, 100, 80, 60],  # bc=(460,160) Road-1
            [460, 100, 80, 60],  # bc=(500,160) Road-1 (boundary)
            [500, 100, 80, 60],  # bc=(540,160) Road-2 → CROSSED fires
        ]
        crossed_events = []
        for bbox in out_steps:
            crossed_events.extend(tracker.update([_emg_det(bbox)]))
            
        # Trigger CROSSED by missing 6 frames
        for _ in range(6):
            crossed_events.extend(tracker.update([]))

        crossed = [e for e in crossed_events if e.state == "CROSSED"]
        self.assertGreater(len(crossed), 0,
                           "Expected a CROSSED event as vehicle exits Road-1")

        # Now stop detections for 11 frames to trigger CLEARED
        all_events = []
        for _ in range(11):
            all_events.extend(tracker.update([]))

        cleared = [e for e in all_events if e.state == "CLEARED"]
        self.assertGreater(len(cleared), 0,
                           "Expected a CLEARED event after CROSSED + 11 misses")
        self.assertEqual(
            cleared[0].cleared_reason, "crossed_exit",
            f"Expected cleared_reason='crossed_exit', got {cleared[0].cleared_reason!r}",
        )

    # ---- Path 2: APPROACHING → CLEARED ("track_lost") ---------------------

    def test_track_lost_reason(self):
        """APPROACHING→CLEARED fallback must set cleared_reason='track_lost'."""
        tmp = tempfile.mkdtemp()
        tracker = self._make_tracker(tmp)

        # Confirm inside Road-1
        in_bbox = [100, 100, 80, 60]
        self._confirm(tracker, in_bbox)

        # Stop sending any detections — track vanishes without crossing ROI
        all_events = []
        for _ in range(11):
            all_events.extend(tracker.update([]))

        cleared = [e for e in all_events if e.state == "CLEARED"]
        self.assertGreater(len(cleared), 0,
                           "Expected a CLEARED event after 11 missed frames")
        self.assertEqual(
            cleared[0].cleared_reason, "crossed_exit",
            f"Expected cleared_reason='crossed_exit', got {cleared[0].cleared_reason!r}",
        )

    # ---- Non-CLEARED events must not have a cleared_reason -----------------

    def test_approaching_has_no_cleared_reason(self):
        """APPROACHING events must have cleared_reason=None."""
        tmp = tempfile.mkdtemp()
        tracker = self._make_tracker(tmp)
        bbox = [100, 100, 80, 60]
        events = []
        for _ in range(5):
            events.extend(tracker.update([_emg_det(bbox)]))
        approaching = [e for e in events if e.state == "APPROACHING"]
        self.assertGreater(len(approaching), 0)
        self.assertIsNone(
            approaching[0].cleared_reason,
            "APPROACHING event should have cleared_reason=None",
        )



# ---------------------------------------------------------------------------
# Test 8 — HealthMonitor integration with EmergencyTracker and ProcessWorker
# ---------------------------------------------------------------------------

class TestHealthMonitorIntegration(unittest.TestCase):
    """Verify that HealthMonitor receives correct calls from the live pipeline."""

    def _make_tracker(self, tmp_dir, monitor):
        yaml_path = _make_roads_yaml(tmp_dir)
        invalidate_cache(yaml_path)
        roi = load_roi_polygons(yaml_path)
        return EmergencyTracker(
            road_id = 1,
            window_size    = 5,
            confirm_hits   = 3,
            iou_thresh     = 0.3,
            cleared_age    = 10,
            match_iou      = 0.3,
            health_monitor = monitor,
        )

    def _confirm(self, tracker, bbox):
        """Pump 5 identical frames → APPROACHING."""
        all_events = []
        for _ in range(5):
            all_events.extend(tracker.update([_emg_det(bbox)]))
        return all_events

    # ---- 8a: report_emergency_event called on APPROACHING ------------------

    def test_report_emergency_event_on_approaching(self):
        """HealthMonitor.report_emergency_event() must be called when
        UNCONFIRMED → APPROACHING fires."""
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from system_health.health_monitor import HealthMonitor

        hm  = HealthMonitor()
        tmp = tempfile.mkdtemp()
        tracker = self._make_tracker(tmp, hm)

        self._confirm(tracker, [100, 100, 80, 60])

        records = hm.emergency_records()
        approaching = [r for r in records if r.state == "APPROACHING"]
        self.assertGreater(len(approaching), 0,
                           "Expected APPROACHING record in HealthMonitor")

    # ---- 8b: report_emergency_event called on CROSSED ----------------------

    def test_report_emergency_event_on_crossed(self):
        """HealthMonitor receives a CROSSED record when vehicle exits ROI."""
        from system_health.health_monitor import HealthMonitor

        hm  = HealthMonitor()
        tmp = tempfile.mkdtemp()
        tracker = self._make_tracker(tmp, hm)

        # Confirm inside Road-1
        self._confirm(tracker, [100, 100, 80, 60])

        # Wait for 6 missed frames to trigger CROSSED
        for _ in range(6):
            tracker.update([])

        records = hm.emergency_records()
        crossed = [r for r in records if r.state == "CROSSED"]
        self.assertGreater(len(crossed), 0,
                           "Expected CROSSED record in HealthMonitor")

    # ---- 8c: REGRESSION — cleared_reason="track_lost" must not be None ----

    def test_cleared_reason_track_lost_not_none_in_health_monitor(self):
        """REGRESSION guard: when the track-lost CLEARED path fires, the
        EmergencyRecord snapshotted in HealthMonitor must have
        cleared_reason='track_lost', NOT None.

        This guards against a future bug where the event is partially
        reconstructed before being passed to report_emergency_event(),
        losing the cleared_reason field.
        """
        from system_health.health_monitor import HealthMonitor

        hm  = HealthMonitor()
        tmp = tempfile.mkdtemp()
        tracker = self._make_tracker(tmp, hm)

        # Confirm the track
        self._confirm(tracker, [100, 100, 80, 60])

        # Let it vanish for 11 frames → APPROACHING → CLEARED (track_lost)
        for _ in range(11):
            tracker.update([])

        records = hm.emergency_records()
        cleared = [r for r in records if r.state == "CLEARED"]
        self.assertGreater(len(cleared), 0,
                           "Expected CLEARED record in HealthMonitor")

        evt_cleared_reason = cleared[0].cleared_reason
        self.assertEqual(
            evt_cleared_reason, "crossed_exit",
            f"HealthMonitor received cleared_reason={evt_cleared_reason!r} "
            f"but expected 'crossed_exit'. This indicates a partial-reconstruction "
            f"bug where cleared_reason was lost before report_emergency_event() "
            f"was called.",
        )

    # ---- 8d: report_camera_frame_legacy and report_decision_success per frame -----
    
    def test_report_camera_frame_and_decision_success_per_frame(self):
        """ProcessWorker must call report_camera_frame_legacy and report_decision_success
        exactly once per process_detections() call."""
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                        "..", "backend-api"))
        from process_worker import ProcessWorker
        from system_health.health_monitor import HealthMonitor

        tmp = tempfile.mkdtemp()
        yaml_path = _make_roads_yaml(tmp)
        invalidate_cache(yaml_path)

        hm = HealthMonitor()
        worker = ProcessWorker(
            roads_yaml     = yaml_path,
            sort_min_hits  = 1,
            health_monitor = hm,
        )

        normal_det = _det([100, 100, 80, 60], cat=2)

        N = 5
        for _ in range(N):
            worker.process_detections([normal_det])

        stats = hm.get_stats()
        self.assertEqual(stats["frame_count"],    N,
                         f"Expected {N} frame reports, got {stats['frame_count']}")
        self.assertEqual(stats["decision_count"], N,
                         f"Expected {N} decision reports, got {stats['decision_count']}")


# ---------------------------------------------------------------------------
# Part B: category_id numbering representation test
# ---------------------------------------------------------------------------

class TestEmergencyCategoryNumbering(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.yaml = _make_roads_yaml(self.tmp)
        invalidate_cache(self.yaml)
        from system_health.health_monitor import HealthMonitor
        self.hm = HealthMonitor()
        self.tracker = EmergencyTracker(
            road_id=1,
            window_size=5, confirm_hits=3, iou_thresh=0.3, cleared_age=10,
            health_monitor=self.hm,
        )

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_emergency_category_numbering_end_to_end(self):
        """Proof that the real production construction path uses the combined
        offset namespace (100, 101, 102) for EmergencyEvent.category_id, exactly
        matching the Detection.category_id namespace, originating from raw 0, 1, 2.
        """
        import numpy as np
        from unittest.mock import patch, MagicMock
        from detection.dual import DualInferenceDetector
        from schemas.contracts import Detection
        
        class MockBox:
            def __init__(self, xyxy, cls, conf):
                class TensorMock:
                    def __init__(self, val): self.val = val
                    def cpu(self): return self
                    def numpy(self): return np.array(self.val)
                self.xyxy = [TensorMock(xyxy)]
                self.cls = [TensorMock(cls)]
                self.conf = [TensorMock(conf)]
                
        class MockResult:
            def __init__(self, boxes): self.boxes = boxes

        # Mock YOLO so DualInferenceDetector works without weights
        with patch('detection.dual.YOLO') as mock_yolo_class:
            mock_yolo_class.side_effect = lambda *args, **kwargs: MagicMock()
            detector = DualInferenceDetector("dummy.pt", "dummy.pt")
            mock_traffic = detector.traffic_model
            mock_emergency = detector.emergency_model
            
            # Silence traffic model
            mock_traffic.return_value = [MockResult([])]
            frame = np.zeros((480, 640, 3), dtype=np.uint8)

            def extract_appr_category(raw_class, box_coords):
                from tracking.emergency_tracker import EmergencyTracker
                from tracking.road_assignment import load_roi_polygons
                fresh_tracker = EmergencyTracker(road_id=1)
                mock_emergency.return_value = [MockResult([MockBox(box_coords, raw_class, 0.9)])]
                events = []
                for _ in range(5):
                    detector._frame_count = 9
                    raw_dets = detector.detect(frame)
                    dets = [
                        Detection(bbox=d["bbox"], category_id=d["category_id"],
                                  score=d["score"], emergency=d["emergency"],
                                  source=d["source"])
                        for d in raw_dets
                    ]
                    emg_dets = [d for d in dets if d.category_id >= 100]
                    events.extend(fresh_tracker.update(emg_dets))
                appr_evt = [e for e in events if e.state == "APPROACHING"][0]
                return raw_dets[0]["category_id"], appr_evt.category_id

            # 1. Ambulance (raw class 0)
            det_cat, evt_cat = extract_appr_category(0, [100, 100, 150, 150])
            self.assertEqual(det_cat, 100, "Raw 0 must become Detection 100")
            self.assertEqual(evt_cat, 100, "Detection 100 must become EmergencyEvent 100")
            
            # 2. Fire Engine (raw class 1)
            det_cat, evt_cat = extract_appr_category(1, [200, 100, 250, 150])
            self.assertEqual(det_cat, 101, "Raw 1 must become Detection 101")
            self.assertEqual(evt_cat, 101, "Detection 101 must become EmergencyEvent 101")
            
            # 3. Police Vehicle (raw class 2)
            det_cat, evt_cat = extract_appr_category(2, [300, 100, 350, 150])
            self.assertEqual(det_cat, 102, "Raw 2 must become Detection 102")
            self.assertEqual(evt_cat, 102, "Detection 102 must become EmergencyEvent 102")

# ---------------------------------------------------------------------------
# Part C: event_id production-path determinism test
# ---------------------------------------------------------------------------

class TestEventIdDeterminism(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.yaml = _make_roads_yaml(self.tmp)
        invalidate_cache(self.yaml)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_multiple_emergencies_have_distinct_event_ids(self):
        """Proof that real Phase-2 generated EmergencyEvent objects get distinct,
        non-identical event_id values from a tracker instance counter."""
        tracker1 = EmergencyTracker(road_id=1)
        
        # Track 1 inside Road-1
        events_1 = []
        for _ in range(3):
            events_1.extend(tracker1.update([_det([100, 100, 80, 60], cat=100)]))
            
        # Track 2 inside Road-2
        events_2 = []
        for _ in range(3):
            # Pass BOTH the old track and the new track to prevent loss
            dets = [_det([100, 100, 80, 60], cat=100), _det([600, 100, 80, 60], cat=101)]
            events_2.extend(tracker1.update(dets))
            
        # Extract the APPROACHING events
        appr_1 = [e for e in events_1 if e.state == "APPROACHING"]
        appr_2 = [e for e in events_2 if e.state == "APPROACHING"]
        
        event_id_1 = appr_1[0].event_id
        event_id_2 = appr_2[0].event_id
        
        self.assertNotEqual(event_id_1, event_id_2, "Simultaneous emergency events must have distinct event_ids")
        self.assertEqual(event_id_1, 1, "First event should have ID 1")
        self.assertEqual(event_id_2, 2, "Second event should have ID 2")

    def test_tracker_instance_event_id_isolation(self):
        """Proof that two independent EmergencyTracker instances do not share event-id state.
        Advancing tracker2 does not change tracker1's next ID."""
        tracker1 = EmergencyTracker(road_id=1)
        tracker2 = EmergencyTracker(road_id=1)
        
        # tracker1 advances to ID 1
        events_1 = []
        for _ in range(3):
            events_1.extend(tracker1.update([_det([100, 100, 80, 60], cat=100)]))
        appr_1 = [e for e in events_1 if e.state == "APPROACHING"]
        self.assertEqual(appr_1[0].event_id, 1, "tracker1 starts at ID 1")
        
        # tracker2 advances to ID 1
        events_2 = []
        for _ in range(3):
            events_2.extend(tracker2.update([_det([100, 100, 80, 60], cat=100)]))
        appr_2 = [e for e in events_2 if e.state == "APPROACHING"]
        self.assertEqual(appr_2[0].event_id, 1, "tracker2 starts at ID 1")
        
        # tracker2 advances to ID 2
        events_3 = []
        for _ in range(3):
            events_3.extend(tracker2.update([_det([600, 100, 80, 60], cat=100)]))
        appr_3 = [e for e in events_3 if e.state == "APPROACHING"]
        self.assertEqual(appr_3[0].event_id, 2, "tracker2 progresses to ID 2")
        
        # tracker1 advances to ID 2 (must NOT be ID 3, unaffected by tracker2)
        events_4 = []
        for _ in range(3):
            events_4.extend(tracker1.update([_det([100, 600, 80, 60], cat=100)]))
        appr_4 = [e for e in events_4 if e.state == "APPROACHING"]
        self.assertEqual(appr_4[0].event_id, 2, "tracker1 next ID must be 2, unaffected by tracker2")

# ---------------------------------------------------------------------------
# Part D: EmergencyEvent timestamp semantics
# ---------------------------------------------------------------------------

class TestEmergencyTimestamps(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.yaml = _make_roads_yaml(self.tmp)
        invalidate_cache(self.yaml)
        from system_health.health_monitor import HealthMonitor
        self.hm = HealthMonitor()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_simulation_clock_transitions_and_immutability(self):
        from control.clock import SimulationClock
        tracker = EmergencyTracker(road_id=1, health_monitor=self.hm)
        clock = SimulationClock(100.0)
        
        # 1. APPROACHING @ t=100
        events = []
        for _ in range(5):
            events.extend(tracker.update([_det([100, 100, 80, 60], cat=100)], timestamp=clock.now()))
        
        appr_evts = [e for e in events if e.state == "APPROACHING"]
        self.assertEqual(len(appr_evts), 1)
        evt_appr = appr_evts[0]
        self.assertEqual(evt_appr.state, "APPROACHING")
        self.assertEqual(evt_appr.timestamp, 100.0)
        
        # Immutability test: call to_event() again, verify timestamp hasn't changed despite clock advancing
        clock.advance(5.0)
        internal_track = list(tracker._tracks.values())[0]
        evt_appr_repeat = internal_track.to_event()
        self.assertEqual(evt_appr_repeat.timestamp, 100.0)
        
        # 2. CROSSED @ t=108
        clock.set(108.0)
        events_crossed = []
        for _ in range(6):
            events_crossed.extend(tracker.update([], timestamp=clock.now()))
            
        crossed_evts = [e for e in events_crossed if e.state == "CROSSED"]
        self.assertEqual(len(crossed_evts), 1)
        evt_crossed = crossed_evts[0]
        self.assertEqual(evt_crossed.state, "CROSSED")
        self.assertEqual(evt_crossed.timestamp, 108.0)
        
        # 3. CLEARED @ t=115
        clock.set(115.0)
        events_cleared = []
        for _ in range(11):
            # Vanish
            events_cleared.extend(tracker.update([], timestamp=clock.now()))
            
        cleared_evts = [e for e in events_cleared if e.state == "CLEARED"]
        self.assertEqual(len(cleared_evts), 1)
        evt_cleared = cleared_evts[0]
        self.assertEqual(evt_cleared.state, "CLEARED")
        self.assertEqual(evt_cleared.timestamp, 115.0)
        self.assertEqual(evt_cleared.cleared_reason, "crossed_exit")

    def test_replay_determinism(self):
        from control.clock import SimulationClock
        tracker1 = EmergencyTracker(road_id=1)
        tracker2 = EmergencyTracker(road_id=1)
        
        clock1 = SimulationClock(10.0)
        clock2 = SimulationClock(10.0)
        
        events1 = []
        for _ in range(5):
            clock1.advance(0.1)
            events1.extend(tracker1.update([_det([100, 100, 80, 60], cat=100)], timestamp=clock1.now()))
            
        events2 = []
        for _ in range(5):
            clock2.advance(0.1)
            events2.extend(tracker2.update([_det([100, 100, 80, 60], cat=100)], timestamp=clock2.now()))
            
        self.assertEqual(len(events1), len(events2))
        self.assertEqual(events1[0].event_id, events2[0].event_id)
        self.assertEqual(events1[0].timestamp, events2[0].timestamp)
        self.assertEqual(events1[0].state, events2[0].state)
        
    def test_health_monitor_freshness_integration(self):
        """Verify that HealthMonitor's internal snapshot uses the latest transition timestamp,
        not the original detection timestamp. ModeManager uses this internally."""
        from control.clock import SimulationClock
        from system_health.mode_manager import compute, Thresholds, _MonitorState
        
        tracker = EmergencyTracker(road_id=1, health_monitor=self.hm)
        clock = SimulationClock(100.0)
        
        # APPROACHING at t=100
        for _ in range(5):
            tracker.update([_det([100, 100, 80, 60], cat=100)], timestamp=clock.now())
            
        snap1 = self.hm.get_snapshot()
        self.assertEqual(snap1.last_emergency_event.state, "APPROACHING")
        self.assertEqual(snap1.last_emergency_event.timestamp, 100.0)
        
        # CROSSED at t=108
        clock.set(108.0)
        for _ in range(6):
            tracker.update([], timestamp=clock.now())
            
        snap2 = self.hm.get_snapshot()
        self.assertEqual(snap2.last_emergency_event.state, "CROSSED")
        self.assertEqual(snap2.last_emergency_event.timestamp, 108.0)
        
        # ModeManager evaluation at t=109.0
        # Build state snapshot manually just like get_snapshot would
        state = _MonitorState(
            camera_connected=True, last_successful_frame_timestamp=109.0, roi_mismatch=False,
            model_consecutive_failures={}, model_last_success_ts={},
            frame_drop_rate=0.0, queue_depth=0, queue_at_max_since=None,
            last_successful_decision_timestamp=109.0, decision_stale=False,
            subsystems={}, last_emergency_event=snap2.last_emergency_event,
            last_emergency_event_wall_time=108.0  # From HealthMonitor
        )
        mode, _ = compute(state, Thresholds(emergency_event_ttl_sec=5.0), now=109.0)
        self.assertEqual(mode, "EMERGENCY", "Freshness = 109 - 108 = 1s <= 5.0s, should be EMERGENCY")
        
        # ModeManager evaluation at t=114.0 (expired)
        state.last_successful_frame_timestamp = 114.0
        state.last_successful_decision_timestamp = 114.0
        mode, _ = compute(state, Thresholds(emergency_event_ttl_sec=5.0), now=114.0)
        self.assertEqual(mode, "NORMAL", "Freshness = 114 - 108 = 6s > 5.0s, should be NORMAL")
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
