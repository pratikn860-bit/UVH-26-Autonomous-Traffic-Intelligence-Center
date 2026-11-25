"""
tracking/sort_tracker.py
========================
Minimal SORT tracker (Simple Online and Realtime Tracking).

Implementation notes
--------------------
* No deep-learning re-ID — only IoU-based greedy/Hungarian association.
* Kalman filter uses a constant-velocity model in image space.
* Velocity is a rolling mean over the last N≤5 centroid positions (deque),
  NOT an instantaneous 2-frame diff — avoids jitter at 640 px inference res.
* Emergency detections (category_id >= 100) must NEVER enter this tracker;
  that filtering is the caller's responsibility.  The tracker adds a guard
  assertion so violations are caught immediately in tests and runtime.

Dependencies: numpy, scipy (both available in the UVH-26 environment).
"""

from __future__ import annotations

import logging
from collections import deque
from typing import List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from schemas.contracts import Detection, Track
from configs.constants import EMERGENCY_CLASS_OFFSET

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_STATE_DIM  = 7   # [cx, cy, s, r, vx, vy, vs]
_MEAS_DIM   = 4   # [cx, cy, s, r]
_IOU_THRESH = 0.3 # minimum IoU to accept an association
_VEL_WINDOW = 5   # centroid history length for rolling velocity average


# ---------------------------------------------------------------------------
# Kalman filter matrices (module-level, built once)
# ---------------------------------------------------------------------------

def _build_kalman_matrices():
    dt = 1.0

    # Transition: constant-velocity
    F = np.eye(_STATE_DIM)
    F[0, 4] = dt   # cx += vx
    F[1, 5] = dt   # cy += vy
    F[2, 6] = dt   # s  += vs

    # Measurement (observe cx, cy, s, r directly)
    H = np.zeros((_MEAS_DIM, _STATE_DIM))
    H[0, 0] = H[1, 1] = H[2, 2] = H[3, 3] = 1.0

    # Process noise
    Q = np.eye(_STATE_DIM)
    Q[4:, 4:] *= 0.01

    # Measurement noise (higher for scale / aspect, lower for position)
    R = np.eye(_MEAS_DIM)
    R[2:, 2:] *= 10.0

    # Initial covariance
    P0 = np.eye(_STATE_DIM)
    P0[4:, 4:] *= 1000.0  # large uncertainty on initial velocity

    return F, H, Q, R, P0


_F, _H, _Q, _R, _P0 = _build_kalman_matrices()


# ---------------------------------------------------------------------------
# Helpers: bbox ↔ Kalman state conversion
# ---------------------------------------------------------------------------

def _xywh_to_state(bbox: list) -> np.ndarray:
    """[x, y, w, h] → [cx, cy, s, r, 0, 0, 0]."""
    x, y, w, h = bbox
    cx = x + w / 2.0
    cy = y + h / 2.0
    s  = w * h          # scale = area
    r  = w / max(h, 1e-6)  # aspect ratio
    return np.array([cx, cy, s, r, 0.0, 0.0, 0.0], dtype=float)


def _state_to_xywh(state: np.ndarray) -> list:
    """Kalman state → [x, y, w, h]."""
    cx, cy, s, r = state[0], state[1], state[2], state[3]
    s = max(s, 1.0)
    w = np.sqrt(s * r)
    h = s / max(w, 1e-6)
    x = cx - w / 2.0
    y = cy - h / 2.0
    return [float(x), float(y), float(w), float(h)]


def _xywh_to_measure(bbox: list) -> np.ndarray:
    """[x, y, w, h] → measurement vector [cx, cy, s, r]."""
    x, y, w, h = bbox
    cx = x + w / 2.0
    cy = y + h / 2.0
    s  = w * h
    r  = w / max(h, 1e-6)
    return np.array([cx, cy, s, r], dtype=float)


def _iou(a: list, b: list) -> float:
    """IoU between two [x, y, w, h] boxes."""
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


def _build_iou_cost(predicted_boxes: list, det_boxes: list) -> np.ndarray:
    """Cost matrix (1 - IoU) of shape (n_tracks, n_dets)."""
    n, m = len(predicted_boxes), len(det_boxes)
    cost = np.ones((n, m), dtype=float)
    for i, pb in enumerate(predicted_boxes):
        for j, db in enumerate(det_boxes):
            cost[i, j] = 1.0 - _iou(pb, db)
    return cost


# ---------------------------------------------------------------------------
# KalmanTrack — per-track state encapsulation
# ---------------------------------------------------------------------------

class KalmanTrack:
    _id_counter = 0

    def __init__(self, det: Detection):
        KalmanTrack._id_counter += 1
        self.track_id    = KalmanTrack._id_counter
        self.category_id = det.category_id
        self.score       = det.score

        # Kalman state & covariance
        self.x = _xywh_to_state(det.bbox)
        self.P = _P0.copy()

        # Rolling centroid history for velocity
        cx = self.x[0]
        cy = self.x[1]
        self._centroid_history: deque = deque([(cx, cy)], maxlen=_VEL_WINDOW)

        # Lifecycle counters
        self.hits         = 1
        self.age          = 0     # frames since last update (0 = updated this frame)
        self.total_hits   = 1

    # ---- Kalman predict step -----------------------------------------------

    def predict(self) -> list:
        """Advance state one frame. Returns predicted [x, y, w, h]."""
        self.x = _F @ self.x
        self.P = _F @ self.P @ _F.T + _Q
        self.age += 1
        return _state_to_xywh(self.x)

    # ---- Kalman update step ------------------------------------------------

    def update(self, det: Detection):
        """Correct with a matched detection."""
        z = _xywh_to_measure(det.bbox)
        S = _H @ self.P @ _H.T + _R
        K = self.P @ _H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - _H @ self.x)
        self.P = (np.eye(_STATE_DIM) - K @ _H) @ self.P

        # Update centroid history → rolling velocity
        cx, cy = self.x[0], self.x[1]
        self._centroid_history.append((cx, cy))

        self.category_id = det.category_id
        self.score       = det.score
        self.hits       += 1
        self.total_hits += 1
        self.age         = 0

    # ---- Rolling velocity --------------------------------------------------

    @property
    def velocity(self) -> tuple[float, float]:
        """Rolling-average velocity (px/frame) from centroid history."""
        pts = list(self._centroid_history)
        if len(pts) < 2:
            return (0.0, 0.0)
        diffs = [(pts[i+1][0] - pts[i][0], pts[i+1][1] - pts[i][1])
                 for i in range(len(pts) - 1)]
        vx = sum(d[0] for d in diffs) / len(diffs)
        vy = sum(d[1] for d in diffs) / len(diffs)
        return (vx, vy)

    # ---- Export to Track dataclass -----------------------------------------

    def to_track(self) -> Track:
        return Track(
            track_id    = self.track_id,
            bbox        = _state_to_xywh(self.x),
            category_id = self.category_id,
            score       = self.score,
            velocity    = self.velocity,
            road_id     = None,
        )


# ---------------------------------------------------------------------------
# SORTTracker — public API
# ---------------------------------------------------------------------------

class SORTTracker:
    """SORT tracker for normal (non-emergency) vehicle detections.

    Parameters
    ----------
    max_age  : frames a track survives without being matched (default 15)
    min_hits : frames a track must be matched before it appears in output
               (suppresses false positives from single-frame noise, default 3)
    iou_threshold : minimum IoU for a detection-to-track association
    """

    def __init__(
        self,
        max_age:       int   = 15,
        min_hits:      int   = 3,
        iou_threshold: float = _IOU_THRESH,
    ):
        self.max_age       = max_age
        self.min_hits      = min_hits
        self.iou_threshold = iou_threshold
        self._tracks: List[KalmanTrack] = []

    # ---- Main update -------------------------------------------------------

    def update(self, detections: List[Detection]) -> List[Track]:
        """Run one frame of SORT.

        Parameters
        ----------
        detections : list of Detection objects with category_id < 100.
                     CALLER must filter emergency detections BEFORE calling.
                     An AssertionError is raised if any emergency detection
                     slips through, making violations visible in tests.

        Returns
        -------
        list of Track objects for confirmed tracks (hits >= min_hits).
        """
        # ---- Guard: no emergency detections allowed -----------------------
        for d in detections:
            assert d.category_id < EMERGENCY_CLASS_OFFSET, (
                f"SORTTracker.update() received an emergency detection "
                f"(category_id={d.category_id}).  Filter them out BEFORE "
                f"calling this method."
            )

        # ---- Predict all existing tracks ----------------------------------
        predicted_boxes = [t.predict() for t in self._tracks]

        # ---- Hungarian association ----------------------------------------
        matched, unmatched_dets, unmatched_tracks = self._associate(
            predicted_boxes, detections
        )

        # ---- Update matched tracks ----------------------------------------
        for ti, di in matched:
            self._tracks[ti].update(detections[di])

        # ---- Create new tracks from unmatched detections ------------------
        for di in unmatched_dets:
            self._tracks.append(KalmanTrack(detections[di]))

        # ---- Age out lost tracks ------------------------------------------
        self._tracks = [t for t in self._tracks if t.age <= self.max_age]

        # ---- Return only confirmed tracks ----------------------------------
        output = []
        for t in self._tracks:
            if t.total_hits >= self.min_hits and t.age == 0:
                output.append(t.to_track())
        return output

    # ---- Association -------------------------------------------------------

    def _associate(
        self,
        predicted_boxes: list,
        detections: List[Detection],
    ) -> tuple[list, list, list]:
        """Hungarian matching → (matched_pairs, unmatched_det_ids, unmatched_track_ids)."""
        if not self._tracks or not detections:
            return [], list(range(len(detections))), list(range(len(self._tracks)))

        det_boxes = [d.bbox for d in detections]
        cost = _build_iou_cost(predicted_boxes, det_boxes)

        row_ind, col_ind = linear_sum_assignment(cost)

        matched, unmatched_dets, unmatched_tracks = [], [], []

        matched_rows = set(row_ind)
        matched_cols = set(col_ind)

        for ri, ci in zip(row_ind, col_ind):
            if cost[ri, ci] <= 1.0 - self.iou_threshold:
                matched.append((ri, ci))
            else:
                unmatched_tracks.append(ri)
                unmatched_dets.append(ci)

        for ti in range(len(self._tracks)):
            if ti not in matched_rows:
                unmatched_tracks.append(ti)

        for di in range(len(detections)):
            if di not in matched_cols:
                unmatched_dets.append(di)

        return matched, unmatched_dets, unmatched_tracks

    # ---- Utility -----------------------------------------------------------

    def reset(self):
        """Clear all tracks (useful between video clips in tests)."""
        self._tracks.clear()
        KalmanTrack._id_counter = 0
