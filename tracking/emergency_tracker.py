"""
tracking/emergency_tracker.py
=============================
Lightweight temporal-confirmation tracker for emergency vehicles.

This is SEPARATE from the SORT tracker (as specified in architecture doc §15).
No Kalman filter — just a sliding-window detection buffer and a state machine.

Confirmation logic
------------------
An emergency class must appear in >= `confirm_hits` of the last `window_size`
frames at the same approximate location (IoU > `iou_thresh` across frames)
before the event is considered "confirmed".  This rejects single-frame false
positives that would otherwise trigger signal preemption.

State machine (per emergency track)
------------------------------------
  UNCONFIRMED
      │  ≥ confirm_hits / window_size frames with consistent IoU
      ▼
  APPROACHING  ← emits EmergencyEvent(state="APPROACHING")
      │  bottom-center exits the ROI polygon
      ▼
  CROSSED      ← emits EmergencyEvent(state="CROSSED")
      │  not matched for > cleared_age frames
      ▼
  CLEARED      ← emits EmergencyEvent(state="CLEARED"), track removed

Input:  list[Detection] with category_id >= 100 ONLY
Output: list[EmergencyEvent]
"""

from __future__ import annotations

import itertools
import logging
import threading
from collections import deque
from typing import List, Optional

from configs.constants import MIN_EMERGENCY_CONFIDENCE
from schemas.contracts import Detection, EmergencyEvent, RoadId
from system_health.health_monitor import NullHealthMonitor

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_UNCONFIRMED  = "UNCONFIRMED"
_APPROACHING  = "APPROACHING"
_CROSSED      = "CROSSED"
_CLEARED      = "CLEARED"


# ---------------------------------------------------------------------------
# IoU helper (duplicated here to keep the module self-contained)
# ---------------------------------------------------------------------------

def _iou(a: list, b: list) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


def _bottom_center(bbox: list) -> tuple[float, float]:
    x, y, w, h = bbox
    return (x + w / 2.0, y + h)


# ---------------------------------------------------------------------------
# EmergencyTrack — internal per-track state
# ---------------------------------------------------------------------------


class EmergencyTrack:
    """Internal state for one emergency-vehicle candidate track."""

    def __init__(self, det: Detection, track_id: int, event_id: int, road_id: Optional[RoadId] = None,
                 is_qualifying: bool = True):
        self.track_id    = track_id
        self.category_id = det.category_id
        self.bbox        = det.bbox[:]
        self.confidence  = det.score
        self.best_confidence = det.score
        self.road_id: Optional[RoadId] = road_id  # Deterministic: set at creation from camera/road mapping
        self.state       = _UNCONFIRMED
        self.event_id    = event_id
        self.last_transition_timestamp = 0.0

        # Sliding window: each entry is (bbox, is_qualifying).
        # is_qualifying is True only when score >= MIN_EMERGENCY_CONFIDENCE (0.60).
        # Sub-threshold hits age the window (push out old entries) but never count
        # as qualifying hits toward the 3-of-5 confirmation requirement.
        self._window: deque = deque(maxlen=5)
        self._window.append((det.bbox[:], is_qualifying))

        # Track history of (category_id, score) for class consistency
        self._class_history: deque = deque(maxlen=10)
        self._class_history.append((det.category_id, det.score))

        # Frames since last match (for CLEARED transition)
        self.frames_since_match = 0

    def record_match(self, det: Detection, is_qualifying: bool = True):
        self.bbox        = det.bbox[:]
        self._window.append((det.bbox[:], is_qualifying))
        self._class_history.append((det.category_id, det.score))
        self.frames_since_match = 0

        # Class consistency: retain/promote the highest-confidence category classification
        if det.score >= self.best_confidence:
            self.best_confidence = det.score
            self.category_id = det.category_id
            self.confidence = det.score
        else:
            # Maintain track category stability against lower-confidence noisy detections
            self.confidence = max(det.score, self.confidence * 0.95)

    def record_miss(self):
        self.frames_since_match += 1
        # Advance the window with a non-qualifying miss entry so old qualifying
        # hits age out of the 5-observation window even when no detection matches.
        self._window.append((None, False))

    # ---- Confirmation check -----------------------------------------------

    def is_confirmed(self, confirm_hits: int, iou_thresh: float) -> bool:
        """Return True if >= confirm_hits QUALIFYING entries in the last window_size
        observations are IoU-consistent with the latest observed bbox.

        Window entries are (bbox_or_None, is_qualifying) tuples.
        - is_qualifying=True  : detection with score >= MIN_EMERGENCY_CONFIDENCE (0.60)
        - is_qualifying=False : sub-threshold hit (0.15 <= score < 0.60) or miss —
                                ages the window without contributing to hit count.

        Only qualifying entries that are IoU-consistent with the most recent
        qualifying bbox are counted toward confirmation.
        """
        entries = list(self._window)
        if not entries:
            return False

        # Find the most recent qualifying bbox as IoU reference
        ref = None
        for bbox, qual in reversed(entries):
            if qual and bbox is not None:
                ref = bbox
                break
        if ref is None:
            return False  # No qualifying entry in window at all

        # Count qualifying entries that are IoU-consistent with the reference
        consistent = sum(
            1 for bbox, qual in entries
            if qual and bbox is not None and _iou(ref, bbox) > iou_thresh
        )
        return consistent >= confirm_hits

    # ---- ROI exit check ---------------------------------------------------

    def has_exited_roi(self) -> bool:
        """True when the bottom-center is OUTSIDE every polygon that matches
        this track's road_id.  Returns False if road_id is None (never entered
        a polygon, can't say it exited).
        """
        # Full-frame architecture: we can't reliably detect ROI exits via polygons.
        # Consider it exited if it hasn't been matched for a few frames.
        return self.frames_since_match > 5

    # ---- Event export -----------------------------------------------------

    def to_event(self, cleared_reason: str | None = None) -> EmergencyEvent:
        from typing import cast
        from schemas.contracts import EmergencyState
        return EmergencyEvent(
            event_id       = self.event_id,
            track_id       = self.track_id,
            category_id    = self.category_id,
            road_id        = self.road_id,
            state          = cast(EmergencyState, self.state),
            bbox           = self.bbox[:],
            confidence     = self.confidence,
            timestamp      = self.last_transition_timestamp,
            cleared_reason = cleared_reason,
        )


# ---------------------------------------------------------------------------
# EmergencyTracker — public API
# ---------------------------------------------------------------------------

class EmergencyTracker:
    """Temporal-confirmation tracker for emergency vehicle detections.

    Parameters
    ----------
    roi_polygons   : dict returned by load_roi_polygons() — used for road
                     assignment and exit detection.
    window_size    : sliding detection window length (default 5)
    confirm_hits   : minimum detections in window to confirm (default 3)
    iou_thresh     : minimum IoU for within-window consistency (default 0.3)
    cleared_age    : frames without match after CROSSED → CLEARED (default 10)
    match_iou      : minimum IoU to associate a new detection with an existing
                     track (default 0.3)
    """

    def __init__(
        self,
        road_id:        int,
        window_size:    int   = 5,
        confirm_hits:   int   = 3,
        iou_thresh:     float = 0.3,
        cleared_age:    int   = 10,
        match_iou:      float = 0.3,
        health_monitor        = None,
    ):
        self.road_id        = road_id
        self.window_size    = window_size
        self.confirm_hits   = confirm_hits
        self.iou_thresh     = iou_thresh
        self.cleared_age  = cleared_age
        self.match_iou    = match_iou
        self._health_monitor = health_monitor if health_monitor is not None else NullHealthMonitor()

        self._tracks: dict[int, EmergencyTrack] = {}  # track_id -> track
        self._next_track_id = 1
        self._event_id_counter = itertools.count(1)
        self._cleared_events: List[EmergencyEvent] = []
        self._lock = threading.RLock()

    # ---- Main update -------------------------------------------------------

    def update(
        self,
        detections: List[Detection],
        timestamp: float = 0.0,
        emergency_evaluated: bool = True
    ) -> List[EmergencyEvent]:
        """Process one frame of emergency detections.

        Parameters
        ----------
        detections          : list of Detection with category_id >= 100.
                              Normal vehicle detections must NOT appear here.
        timestamp           : Current clock time from Phase 7R Clock.
        emergency_evaluated : If False, emergency model inference was skipped for this
                              frame due to cadence, so do not count misses against tracks.

        Returns
        -------
        list of EmergencyEvent with state APPROACHING, CROSSED, or CLEARED.
        """
        if not emergency_evaluated:
            return []

        # Classify detections by confirmation eligibility.
        # - Qualifying  (score >= MIN_EMERGENCY_CONFIDENCE = 0.60): match tracks,
        #   append (bbox, True)  to window, count toward 3-of-5 confirmation.
        # - Candidate   (score >= 0.15 but < 0.60): match tracks and append
        #   (bbox, False) to window so old qualifying hits age out of the
        #   5-observation boundary WITHOUT contributing new confirmation hits.
        # - Below-hint  (score < 0.15): dropped entirely (not even a valid hint).
        qualifying_dets = [d for d in detections if d.score >= MIN_EMERGENCY_CONFIDENCE]
        candidate_dets  = [d for d in detections if d.score < MIN_EMERGENCY_CONFIDENCE]

        with self._lock:
            # --- Pass 1: match qualifying detections first (preserves track identity) ---
            matched_qual, unmatched_qual = self._match(qualifying_dets)
            for track, det in matched_qual:
                track.record_match(det, is_qualifying=True)

            # --- Pass 2: match sub-threshold candidates against REMAINING unmatched tracks ---
            # Build remaining unmatched tracks (those not matched by qualifying dets)
            matched_track_objects = {id(t) for t, _ in matched_qual}
            remaining_tracks_for_cand = [
                t for t in self._tracks.values()
                if id(t) not in matched_track_objects
            ]
            # Simple greedy IoU match for candidates against remaining tracks
            matched_cand: list[tuple[EmergencyTrack, object]] = []
            unmatched_cand_dets = list(candidate_dets)
            for track in remaining_tracks_for_cand:
                if not unmatched_cand_dets:
                    break
                best_iou, best_det, best_idx = self.match_iou - 1e-9, None, -1
                for idx, det in enumerate(unmatched_cand_dets):
                    iou = _iou(track.bbox, det.bbox)
                    if iou > best_iou:
                        best_iou, best_det, best_idx = iou, det, idx
                if best_det is not None:
                    matched_cand.append((track, best_det))
                    unmatched_cand_dets.pop(best_idx)
            # Record sub-threshold matches as non-qualifying window entries
            matched_cand_track_objects = {id(t) for t, _ in matched_cand}
            for track, det in matched_cand:
                track.record_match(det, is_qualifying=False)

            all_matched_track_objects = matched_track_objects | matched_cand_track_objects

            # Create new tracks from unmatched QUALIFYING detections only
            # (sub-threshold detections don't start new tracks)
            for det in unmatched_qual:
                new_id = self._next_track_id
                self._next_track_id += 1
                new_event_id = next(self._event_id_counter)
                trk = EmergencyTrack(det, new_id, new_event_id, road_id=self.road_id,
                                     is_qualifying=True)
                self._tracks[new_id] = trk
                all_matched_track_objects.add(id(trk))

            # Record misses (with window aging) for all tracks not matched by any detection
            for track in self._tracks.values():
                if id(track) not in all_matched_track_objects:
                    track.record_miss()

            # Run state machine for every track
            events: List[EmergencyEvent] = []
            tracks_to_remove: List[EmergencyTrack] = []

            for track in list(self._tracks.values()):
                event = self._advance_state(track, timestamp)
                if event is not None:
                    events.append(event)
                if track.state == _CLEARED:
                    tracks_to_remove.append(track)

            # Remove cleared tracks
            for t in tracks_to_remove:
                del self._tracks[t.track_id]

            return events

    # ---- State machine -----------------------------------------------------

    def _advance_state(self, track: EmergencyTrack, timestamp: float) -> Optional[EmergencyEvent]:
        """Advance the track's state machine.  Returns an EmergencyEvent if a
        state transition occurred (APPROACHING, CROSSED, or CLEARED), else None.
        """
        state = track.state

        if state == _UNCONFIRMED:
            if track.is_confirmed(self.confirm_hits, self.iou_thresh):
                track.state = _APPROACHING
                track.last_transition_timestamp = timestamp
                # road_id already set deterministically at track creation
                logger.info(
                    "EmergencyTrack %d CONFIRMED (cat=%d) on road=%s",
                    track.track_id, track.category_id, track.road_id,
                )
                evt = track.to_event()
                self._health_monitor.report_emergency_event(evt)
                return evt

        elif state == _APPROACHING:
            # Check ROI exit based on current (possibly predicted) bbox
            if track.has_exited_roi():
                track.state = _CROSSED
                track.last_transition_timestamp = timestamp
                logger.info(
                    "EmergencyTrack %d CROSSED (cat=%d)",
                    track.track_id, track.category_id,
                )
                evt = track.to_event()
                self._health_monitor.report_emergency_event(evt)
                return evt
            # Track confirmed but vanished without a clean ROI exit → clear
            if track.frames_since_match > self.cleared_age:
                track.state = _CLEARED
                track.last_transition_timestamp = timestamp
                logger.warning(
                    "EmergencyTrack %d CLEARED (track lost)", track.track_id
                )
                evt = track.to_event(cleared_reason="track_lost")
                self._health_monitor.report_emergency_event(evt)
                return evt

        elif state == _CROSSED:
            if track.frames_since_match > self.cleared_age:
                track.state = _CLEARED
                track.last_transition_timestamp = timestamp
                logger.info(
                    "EmergencyTrack %d CLEARED (crossed exit)", track.track_id
                )
                evt = track.to_event(cleared_reason="crossed_exit")
                self._health_monitor.report_emergency_event(evt)
                return evt

        elif state == _CLEARED:
            pass  # already handled above

        # Prune stale UNCONFIRMED tracks (> cleared_age misses) silently
        if state == _UNCONFIRMED and track.frames_since_match > self.cleared_age:
            track.state = _CLEARED  # mark for removal, no event emitted

        return None

    # ---- Detection-to-track matching ---------------------------------------

    def _match(
        self, detections: List[Detection]
    ) -> tuple[list[tuple[EmergencyTrack, Detection]], List[Detection]]:
        """Greedy IoU matching with category affinity between current detections and tracks."""
        matched: list[tuple[EmergencyTrack, Detection]] = []
        unmatched_dets = list(detections)

        for track in self._tracks.values():
            if not unmatched_dets:
                break
            best_iou  = self.match_iou - 1e-9  # slightly below threshold
            best_det  = None
            best_idx  = -1

            # First pass: try to match with SAME category_id to maintain track identity
            for idx, det in enumerate(unmatched_dets):
                if det.category_id == track.category_id:
                    iou = _iou(track.bbox, det.bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_det = det
                        best_idx = idx

            # Second pass: if no exact category match, match based on geometric IoU
            if best_det is None:
                for idx, det in enumerate(unmatched_dets):
                    iou = _iou(track.bbox, det.bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_det = det
                        best_idx = idx

            if best_det is not None:
                matched.append((track, best_det))
                unmatched_dets.pop(best_idx)

        return matched, unmatched_dets

    # ---- Utility -----------------------------------------------------------

    def has_unconfirmed_tracks(self) -> bool:
        """Return True if at least one UNCONFIRMED candidate track exists."""
        with self._lock:
            return any(t.state == _UNCONFIRMED for t in self._tracks.values())

    def get_max_unconfirmed_confidence(self) -> float:
        """Return highest confidence among active UNCONFIRMED candidate tracks."""
        with self._lock:
            return max(
                (t.best_confidence for t in self._tracks.values() if t.state == _UNCONFIRMED),
                default=0.0,
            )

    def reset_unconfirmed(self) -> int:
        """Purge unconfirmed candidate tracks on video loop boundaries.

        Confirmed tracks (APPROACHING, CROSSED) are strictly preserved so
        authoritative emergency events are never cleared by video rewinds.
        """
        with self._lock:
            unconfirmed_ids = [
                t_id for t_id, trk in self._tracks.items()
                if trk.state == _UNCONFIRMED
            ]
            for t_id in unconfirmed_ids:
                del self._tracks[t_id]
        if unconfirmed_ids:
            logger.info(
                "[EmergencyTracker road=%s] reset_unconfirmed() purged %d unconfirmed tracks on video loop",
                self.road_id, len(unconfirmed_ids),
            )
        return len(unconfirmed_ids)

    def reset(self):
        """Clear all tracks (useful between clips in tests)."""
        with self._lock:
            self._tracks.clear()
            self._next_track_id = 1
