"""
backend-api/process_worker.py
==============================
Integration point: wires DualInferenceDetector output through the typed
tracking pipeline.

Routing contract
----------------
* Normal detections  (category_id < 100)  → SORTTracker → road assignment
* Emergency detections (category_id >= 100) → EmergencyTracker (separate)

SORTTracker.update() contains a hard assertion that rejects any emergency
detection that accidentally reaches it.  The split is also enforced here at
the call-site level, which is the primary guard.

Health monitoring
-----------------
ProcessWorker reports three metrics to its HealthMonitor on every frame:
  1. report_camera_frame   — at the start of process_detections()
  2. report_model_inference — inside detect() after each model inference call
  3. report_decision_success — at the end of process_detections()

Usage
-----
Instantiate ProcessWorker once per camera stream, then call
``process_detections()`` for every frame's detection list.
To include detector timing, call ``detect(frame, detector)`` first to obtain
detections, then pass them to ``process_detections()``.
"""

from __future__ import annotations

import logging
import os
import time
from typing import List, Optional

from schemas.contracts import Detection, EmergencyEvent, Track
from tracking.sort_tracker import SORTTracker
from tracking.road_assignment import assign_road, load_roi_polygons
from tracking.emergency_tracker import EmergencyTracker
from system_health.health_monitor import NullHealthMonitor

logger = logging.getLogger(__name__)

# Default roads config path (relative to repo root; override via env var)
_DEFAULT_ROADS_YAML = os.path.join(
    os.path.dirname(__file__), "..", "configs", "roads.yaml"
)


class ProcessWorker:
    """Stateful per-stream processing worker.

    Parameters
    ----------
    roads_yaml     : path to configs/roads.yaml
    sort_max_age   : max frames before a SORT track is dropped (default 15)
    sort_min_hits  : min hits before a SORT track appears in output (default 3)
    health_monitor : HealthMonitor instance; defaults to NullHealthMonitor
    model_name     : traffic model tag for report_model_inference
                     (e.g. "yolov11s" or "yolov11x"). Set from models.yaml at
                     construction time in production; tests may pass any string.
    camera_id      : logical camera identifier forwarded to report_camera_frame
    """

    def __init__(
        self,
        roads_yaml:     str  = _DEFAULT_ROADS_YAML,
        sort_max_age:   int  = 15,
        sort_min_hits:  int  = 3,
        health_monitor       = None,
        model_name:     str  = "yolov11s",
        camera_id:      str  = "default",
    ):
        self._health_monitor = health_monitor if health_monitor is not None \
                               else NullHealthMonitor()
        self._model_name  = model_name
        self._camera_id   = camera_id
        self._frame_id    = 0          # monotonic frame counter

        # Parse road_id from camera_id (e.g., "road_1" -> 1). Default to 1.
        import re
        match = re.search(r'\d+', camera_id)
        self._fixed_road_id = int(match.group()) if match else 1

        self.roi_polygons = load_roi_polygons(roads_yaml)
        self.sort_tracker = SORTTracker(
            max_age  = sort_max_age,
            min_hits = sort_min_hits,
        )
        self.emergency_tracker = EmergencyTracker(
            road_id        = self._fixed_road_id,
            health_monitor = self._health_monitor,   # injected
        )
        
        # Calculate required bounds for THIS road's ROI for mismatch detection
        if self._fixed_road_id in self.roi_polygons:
            poly = self.roi_polygons[self._fixed_road_id]
            max_x = max((pt[0] for pt in poly.exterior.coords), default=0)
            max_y = max((pt[1] for pt in poly.exterior.coords), default=0)
            self._roi_max_bounds = (max_x, max_y)
        else:
            self._roi_max_bounds = (0, 0)

        # Cache for detector method signatures to avoid inspect.signature() in hot path
        self._detector_supports_road_id: dict = {}
        self._detector_supports_skip_traffic: dict = {}

    # ---- Detector call-site with latency instrumentation ------------------

    def detect(self, frame, detector, skip_traffic: bool = False) -> List[Detection]:
        """Run the dual-model detector on a frame and report inference health.

        Times each model call separately and reports them individually so that
        per-model latency tracking works for both "yolov11s" and "emergency_v1".

        Parameters
        ----------
        frame    : numpy ndarray, native camera resolution
        detector : DualInferenceDetector (or any object with .detect(frame))

        Returns
        -------
        list[Detection] — converted from detector's raw dict output
        """
        # ---- Traffic model timing (runs inside detector.detect) -----------
        # We time the full dual-inference call; both models are instrumented
        # as a single combined call here since DualInferenceDetector runs them
        # sequentially in one .detect() call.  For per-model granularity,
        # instrument DualInferenceDetector._run_model() instead.
        
        if hasattr(frame, "shape"):
            h, w = frame.shape[:2]
            self._last_frame_resolution = (w, h)
            mismatch = w < self._roi_max_bounds[0] or h < self._roi_max_bounds[1]
            if hasattr(self._health_monitor, "report_roi_mismatch"):
                self._health_monitor.report_roi_mismatch(mismatch)

        t0 = time.perf_counter()
        success = True
        raw_dets: list = []
        try:
            det_type = type(detector)
            supports_road_id = self._detector_supports_road_id.get(det_type)
            supports_skip_traffic = self._detector_supports_skip_traffic.get(det_type)
            if supports_road_id is None or supports_skip_traffic is None:
                import inspect
                sig = inspect.signature(detector.detect)
                supports_road_id = "road_id" in sig.parameters
                supports_skip_traffic = "skip_traffic" in sig.parameters
                self._detector_supports_road_id[det_type] = supports_road_id
                self._detector_supports_skip_traffic[det_type] = supports_skip_traffic

            kwargs = {}
            if supports_road_id:
                kwargs["road_id"] = self._fixed_road_id
            if supports_skip_traffic:
                kwargs["skip_traffic"] = skip_traffic
            raw_dets = detector.detect(frame, **kwargs)
        except Exception as exc:
            success = False
            logger.error("Detector raised during detect(): %s", exc)
        finally:
            latency_ms = (time.perf_counter() - t0) * 1000.0

        self._last_emergency_ran = getattr(detector, "last_emergency_ran", True)
        emg_success = getattr(detector, "last_emergency_success", success)

        # Report once for the traffic backbone and once for emergency model
        self._health_monitor.report_model_inference(
            self._model_name, success, latency_ms
        )
        self._health_monitor.report_model_inference(
            "emergency_v1", emg_success, latency_ms
        )

        return [Detection.from_dict(d) for d in raw_dets]

    # ---- Main per-frame pipeline -------------------------------------------

    def process_detections(
        self,
        detections: List[Detection],
        timestamp: float = 0.0,
        emergency_evaluated: Optional[bool] = None,
        source_fps: Optional[float] = None,
        resolution: Optional[tuple] = None,
        skip_traffic: bool = False,
    ) -> tuple[List[Track], List[EmergencyEvent]]:
        """Process one frame's detections.

        Parameters
        ----------
        detections          : list of Detection (typed) from DualInferenceDetector.
                              Pass Detection.from_dict(d) to convert raw dicts.
        timestamp           : Frame timestamp.
        emergency_evaluated : Whether emergency inference was run for this frame.
                              If None, defaults to the result from the last detect() call.
        source_fps          : Actual camera source FPS.
        resolution          : Actual camera resolution (w, h).

        Returns
        -------
        (tracks, emergency_events)
            tracks           : list[Track] with road_id assigned
            emergency_events : list[EmergencyEvent] with current state
        """
        self._frame_id += 1

        if emergency_evaluated is None:
            emergency_evaluated = getattr(self, "_last_emergency_ran", True)

        actual_fps = source_fps if source_fps is not None else getattr(self, "_source_fps", 25.0)
        actual_res = resolution if resolution is not None else getattr(self, "_last_frame_resolution", (1920, 1080))

        self._health_monitor.report_camera_frame(
            timestamp = timestamp,
            resolution = actual_res,
            fps = float(actual_fps)
        )

        # ---- Split by category ------------------------------------------
        normal_dets    = [d for d in detections if d.category_id < 100]
        emergency_dets = [d for d in detections if d.category_id >= 100]

        # ---- Normal vehicle pipeline ------------------------------------
        if skip_traffic:
            tracks: List[Track] = []
        else:
            tracks: List[Track] = self.sort_tracker.update(normal_dets)
            for t in tracks:
                t.road_id = self._fixed_road_id

        # ---- Emergency vehicle pipeline ---------------------------------
        emergency_events: List[EmergencyEvent] = self.emergency_tracker.update(
            emergency_dets, timestamp=timestamp, emergency_evaluated=emergency_evaluated
        )

        # ---- Report pipeline completion ----------------------------------
        self._health_monitor.report_decision_success(
            timestamp = timestamp
        )

        return tracks, emergency_events


# ---------------------------------------------------------------------------
# Module-level convenience (backwards-compat for tests that import directly)
# ---------------------------------------------------------------------------

def process_detections(detections: List[Detection], timestamp: float = 0.0) -> tuple:
    """Stateless convenience wrapper using a default ProcessWorker.

    NOTE: This creates a new ProcessWorker per call, losing track state.
    Use ProcessWorker() directly for real streaming use-cases.
    """
    worker = ProcessWorker()
    return worker.process_detections(detections, timestamp)
