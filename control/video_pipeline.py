"""
control/video_pipeline.py
=========================
High-Performance Continuous Video Processing Pipeline

Architecture
------------
Four independent decoder threads run at TRUE 1× source speed.
One inference thread continuously pulls the latest frame from each road.

Video and AI are FULLY DECOUPLED:
  - Decoder paces at source FPS using wall-clock timing
  - AI runs as fast as it can, always processing the newest available frame
  - Video is NEVER slowed/stopped/accelerated by AI speed

Buffer design: LatestFrameBuffer(capacity=2)
  - Decoder pushes newest frame
  - If buffer is full, oldest frame is dropped (AI skips it — that is OK)
  - AI pops the newest frame available
  - This prevents AI backpressure from affecting video playback
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional, Dict, Any

import cv2

from control.clock import Clock, SimulationClock
from control.signal_state_machine import SignalStateMachine
from control.decision_store import DecisionStore, TrafficDecision, is_immediate_emergency_publication_enabled
from system_health.health_monitor import HealthMonitor, NullHealthMonitor
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend-api"))
from process_worker import ProcessWorker
from tracking.road_metrics import RoadMetrics
from decision.road_load import RoadLoadEngine
from decision.fairness_scheduler import FairnessScheduler
from decision.emergency_manager import EmergencyManager
from detection.dual import VALID_EMERGENCY_CATEGORY_IDS

logger = logging.getLogger(__name__)


def is_emergency_candidate_burst_enabled() -> bool:
    """Check if the Step 5 asymmetric surveillance & candidate burst architecture is enabled."""
    return os.environ.get("UVH26_EMERGENCY_CANDIDATE_BURST", "false").lower() in ("true", "1", "yes")


def is_valid_emergency_candidate_detection(det: Any) -> bool:
    """Strict gate for typed Detection objects activating candidate burst scheduling."""
    if det is None:
        return False
    source = getattr(det, "source", None)
    category_id = getattr(det, "category_id", None)
    score = getattr(det, "score", None)
    emergency = getattr(det, "emergency", None)
    return (
        source == "emergency_v1"
        and category_id in VALID_EMERGENCY_CATEGORY_IDS
        and isinstance(score, (int, float))
        and not isinstance(score, bool)
        and score >= 0.15
        and emergency is True
    )


class LatestFrameBuffer:
    """Thread-safe bounded buffer that keeps only the most recent frames.
    
    When full, drops the OLDEST frame. This ensures:
    - AI always processes the newest available frame
    - Decoder never blocks waiting for AI to consume
    """

    def __init__(self, capacity: int = 2):
        self.capacity = capacity
        self._queue = []
        self._lock = threading.Lock()

        # Telemetry
        self.frames_received = 0
        self.frames_dropped = 0

    def push(self, frame: Any, timestamp: float, frame_idx: int, t_decoded: Optional[float] = None) -> None:
        with self._lock:
            self.frames_received += 1
            if len(self._queue) >= self.capacity:
                # Drop oldest to make room for new frame
                old_item = self._queue.pop(0)
                if isinstance(old_item, dict):
                    old_item["frame"] = None
                del old_item
                self.frames_dropped += 1
            self._queue.append({
                "frame": frame,
                "timestamp": timestamp,
                "frame_idx": frame_idx,
                "t_decoded": t_decoded if t_decoded is not None else time.time()
            })

    def pop(self, block: bool = True, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        start = time.time()
        while True:
            with self._lock:
                if self._queue:
                    item = self._queue.pop(0)
                    item["t_submitted"] = time.time()
                    return item
            if not block:
                return None
            if timeout is not None and (time.time() - start) >= timeout:
                return None
            time.sleep(0.001)

    def pop_latest(self, block: bool = False, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Pop the freshest frame, immediately discarding older stale frames in the queue.
        Releases image memory references of dropped frames.
        """
        start = time.time()
        while True:
            with self._lock:
                if self._queue:
                    while len(self._queue) > 1:
                        stale = self._queue.pop(0)
                        if isinstance(stale, dict):
                            stale["frame"] = None
                        del stale
                        self.frames_dropped += 1
                    item = self._queue.pop(0)
                    item["t_submitted"] = time.time()
                    return item
            if not block:
                return None
            if timeout is not None and (time.time() - start) >= timeout:
                return None
            time.sleep(0.001)

    def flush(self) -> None:
        """Clear all buffered frames and release image references."""
        with self._lock:
            for item in self._queue:
                if isinstance(item, dict):
                    item["frame"] = None
            self._queue.clear()

    @property
    def depth(self) -> int:
        with self._lock:
            return len(self._queue)


class VideoPipeline:
    def __init__(
        self,
        video_paths: Dict[int, str],
        clock: Clock,
        decision_store: DecisionStore,
        health_monitor: HealthMonitor,
        detector: Any,
        roads_yaml: str,
        signal_controller: Optional[SignalStateMachine] = None,
        frame_buffer_capacity: int = 2,
        x_model_validation_interval_frames: int = 30,
        dense_scene_threshold: float = 0.8,
        mode: str = "REALTIME_MODE",
        emergency_candidate_burst_enabled: Optional[bool] = None,
        traffic_cadence: int = 2,
    ):
        self.video_paths = video_paths
        self.clock = clock
        self.decision_store = decision_store
        self.health_monitor = health_monitor
        self.signal_controller = signal_controller
        self.detector = detector

        self.frame_buffers = {rid: LatestFrameBuffer(capacity=frame_buffer_capacity) for rid in video_paths}
        self.process_workers = {
            rid: ProcessWorker(
                roads_yaml=roads_yaml,
                health_monitor=health_monitor,
                camera_id=f"road_{rid}"
            )
            for rid in video_paths
        }

        self.x_model_interval = x_model_validation_interval_frames
        self.dense_scene_threshold = dense_scene_threshold
        self.mode = mode

        self._exceptions = {}

        self.road_metrics = RoadMetrics(health_monitor=self.health_monitor)
        self.road_load_engine = RoadLoadEngine()
        self.fairness_scheduler = FairnessScheduler(max_consecutive_priority=2, round_robin=True)
        self.emergency_manager = EmergencyManager()

        self.latest_frames = {}
        self.latest_detections = {}
        self.latest_tracks = {}
        self.latest_emergencies = {}
        self._traffic_track_cache: Dict[int, dict] = {}
        self._traffic_cache_seq: Dict[int, int] = {rid: 0 for rid in video_paths}
        self.traffic_cache_ttl_sec: float = 2.0
        self.traffic_cadence: int = max(1, int(traffic_cadence))
        self._last_processed_frame_key: Dict[int, tuple] = {}

        # Persistent active emergency set: keyed by track_id.
        # Populated on APPROACHING, cleared on CLEARED.
        # This ensures resolve_signal_decision() sees active emergencies on
        # EVERY frame, not only the frame where the state transition fired.
        self._active_emergency_events: dict = {}

        # Emergency event history list for dashboard telemetry
        self.emergency_history: list = []

        # display_frames: updated by decoder at source FPS (true 1× paced)
        # The API video stream reads from here for display
        self.display_frames = {}
        self.display_seq = {rid: 0 for rid in self.video_paths.keys()}
        self.display_timestamps = {rid: 0.0 for rid in self.video_paths.keys()}
        self.display_resolutions = {rid: (0, 0) for rid in self.video_paths.keys()}
        self.decoded_frame_counts = {rid: 0 for rid in self.video_paths.keys()}

        # source_fps: actual FPS read from each video file
        # Used by the API streaming endpoint to pace the MJPEG stream
        self.source_fps: Dict[int, float] = {}
        self.source_resolutions: Dict[int, tuple] = {}

        # AI FPS tracking
        self.ai_fps_rates = {rid: 0.0 for rid in self.video_paths.keys()}

        # Latency breakdown and timestamps for real-time validation
        self.latency_stats: dict = {}
        self._first_emergency_detected_ts: dict = {}
        self.last_emergency_detection_delay_ms: Optional[float] = None

        # Fairness tracking (preserve cursor across emergency interruptions)
        self._last_green_road = None
        self._last_normal_phase_start = None
        self._last_diag_log_ts = 0.0
        self._inference_start_wall_ts = 0.0
        self.road_diagnostics: Dict[int, dict] = {
            rid: {
                "frames_captured": 0,
                "emergency_inference_calls": 0,
                "traffic_inference_calls": 0,
                "duplicate_frames_skipped": 0,
                "raw_emergency_detections": 0,
                "qualifying_candidates": 0,
                "qualified_detections": 0,
                "rejected_detections": 0,
                "confirmed_emergencies": 0,
                "last_tracker_id": None,
                "last_class_id": None,
                "last_confidence": None,
                "confirmation_latency_ms": None,
                "last_publication_status": "NONE",
            }
            for rid in video_paths
        }

        # Feature flag: Immediate Emergency Alert Publication (Task 1)
        self._immediate_publication_enabled = is_immediate_emergency_publication_enabled()

        # Feature flag: Asymmetric Emergency Surveillance & Candidate Burst (Step 5 / Gate 8)
        self._emergency_candidate_burst_enabled = (
            is_emergency_candidate_burst_enabled()
            if emergency_candidate_burst_enabled is None
            else bool(emergency_candidate_burst_enabled)
        )

        # Dynamic Road Scheduler state (Task 3 + Step 5 4-Tier Scheduler)
        self._candidate_lock = threading.RLock()
        self._road_scheduler_last_time = {rid: 0.0 for rid in video_paths}
        self._road_scheduler_consecutive = {rid: 0 for rid in video_paths}
        self._road_scheduler_last_road = None
        self._road_scheduler_max_consecutive = 2
        self._road_scheduler_candidate_burst_max = 3
        self._hard_starvation_ceiling_sec = 1.20
        self._starvation_threshold_sec = 0.80
        self._active_emergency_candidate_roads = set()
        self._hint_cooldown_turns = 6
        self._unverified_hint_pending: Dict[int, bool] = {rid: False for rid in video_paths}
        self._hint_cooldown_until_turn: Dict[int, int] = {rid: 0 for rid in video_paths}

        # Video epoch & asymmetric traffic cadence counters (Step 5 / Gates 1 & 4)
        self.playback_epochs = {rid: 1 for rid in video_paths}
        self._road_turn_counts = {rid: 0 for rid in video_paths}
        self.confirmed_event_ttl_sec = 25.0

        self.is_running = False
        self._decoder_threads = []
        self._inference_thread = None

    def start(self):
        if self.is_running:
            logger.info("[VideoPipeline] start() called but pipeline is already running")
            return
        logger.info("[VideoPipeline] Starting video decoders and InferenceWorker...")
        # Clean any stale frame buffers on restart
        for buf in self.frame_buffers.values():
            buf.flush()
        # Reset tracker states on restart
        for worker in self.process_workers.values():
            worker.emergency_tracker.reset()
            worker.sort_tracker.reset()
        self._active_emergency_events.clear()
        self._first_emergency_detected_ts.clear()
        self._traffic_track_cache.clear()
        self._traffic_cache_seq = {rid: 0 for rid in self.video_paths}
        self._last_processed_frame_key.clear()
        self.last_emergency_detection_delay_ms = None
        self.latency_stats.clear()
        self.latest_frames.clear()

        # Reset scheduler state on start
        with self._candidate_lock:
            self._road_scheduler_last_time = {rid: 0.0 for rid in self.video_paths}
            self._road_scheduler_consecutive = {rid: 0 for rid in self.video_paths}
            self._road_scheduler_last_road = None
            self._active_emergency_candidate_roads.clear()
            self._unverified_hint_pending = {rid: False for rid in self.video_paths}
            self._hint_cooldown_until_turn = {rid: 0 for rid in self.video_paths}
            self.playback_epochs = {rid: 1 for rid in self.video_paths}
            self._road_turn_counts = {rid: 0 for rid in self.video_paths}

        self.is_running = True
        self._decoder_threads = []
        for rid, path in self.video_paths.items():
            t = threading.Thread(
                target=self._decoder_loop,
                args=(rid, path),
                daemon=True,
                name=f"Decoder_{rid}"
            )
            t.start()
            self._decoder_threads.append(t)

        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            daemon=True,
            name="InferenceWorker"
        )
        self._inference_thread.start()
        logger.info("[VideoPipeline] 4 Decoder threads and InferenceWorker started successfully")

    def stop(self):
        logger.info("[VideoPipeline] Stopping VideoPipeline...")
        self.is_running = False
        for t in self._decoder_threads:
            t.join(timeout=2.0)
        if self._inference_thread:
            self._inference_thread.join(timeout=2.0)
        # Flush buffers on stop
        for buf in self.frame_buffers.values():
            buf.flush()
        self._active_emergency_events.clear()
        with self._candidate_lock:
            self._active_emergency_candidate_roads.clear()
            self._unverified_hint_pending = {rid: False for rid in self.video_paths}
            self._hint_cooldown_until_turn = {rid: 0 for rid in self.video_paths}
        self.latest_frames.clear()
        logger.info("[VideoPipeline] VideoPipeline stopped cleanly")

    def update_video_source(self, road_id: int, path: str):
        """Update the video source path for a specific road."""
        if road_id not in self.video_paths:
            self.frame_buffers[road_id] = LatestFrameBuffer(capacity=2)
            self.display_seq[road_id] = 0
            self.display_timestamps[road_id] = 0.0
            self.display_resolutions[road_id] = (0, 0)
            self.decoded_frame_counts[road_id] = 0
            self.ai_fps_rates[road_id] = 0.0
            self.playback_epochs[road_id] = 1
            self._road_turn_counts[road_id] = 0
        with self._candidate_lock:
            self._unverified_hint_pending[road_id] = False
            self._hint_cooldown_until_turn[road_id] = 0
            self._active_emergency_candidate_roads.discard(road_id)
        self.video_paths[road_id] = path
        logger.info(f"[VideoPipeline] Road {road_id} video source updated to: {path}")

    def _decoder_loop(self, road_id: int, path: str):
        """
        Decoder loop for one road.

        Reads every frame from the video in order, paces output at TRUE 1×
        source speed using wall-clock timing, loops when EOF is reached.

        The decoder writes to BOTH:
          1. display_frames[road_id]  — latest frame for MJPEG stream (at source FPS)
          2. frame_buffers[road_id]   — bounded buffer for AI inference

        Video playback is completely independent of AI inference speed.
        """
        try:
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                logger.error(f"[Decoder {road_id}] Failed to open {path}")
                return

            fps = cap.get(cv2.CAP_PROP_FPS) if hasattr(cap, "get") else 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if hasattr(cap, "get") else 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if hasattr(cap, "get") else 1920
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if hasattr(cap, "get") else 1080
            if not fps or fps <= 0:
                fps = 25.0
            frame_time = 1.0 / fps

            # Store source FPS and resolution for use by API and telemetry
            self.source_fps[road_id] = fps
            self.source_resolutions[road_id] = (width, height)

            # For 4K Road 2 (3840x2160), downscale display copy to 960x540 for fast JPEG encode
            # to prevent blocking event loop while preserving full frame for AI inference
            is_4k = (width >= 3840 and height >= 2160)
            disp_size = (960, 540) if is_4k else (width, height)
            self.display_resolutions[road_id] = disp_size

            has_grab = hasattr(cap, "grab") and hasattr(cap, "retrieve")
            # Stride high-FPS 4K sources (e.g. 50 FPS -> 25 FPS retrieve) so 4K YUV->BGR conversion
            # doesn't saturate CPU and trigger catch-up spirals while still feeding >24 FPS display & AI.
            decode_stride = 2 if (is_4k and fps >= 40.0 and has_grab) else 1

            logger.info(
                "[Decoder %d] Opened %s | FPS=%.1f | Res=%dx%d (disp=%dx%d) | total_frames=%d | duration=%.1fs | grab_opt=%s | stride=%d",
                road_id, path, fps, width, height, disp_size[0], disp_size[1], total_frames, total_frames / fps if fps > 0 else 0, has_grab, decode_stride
            )

            loop_count = 0
            while self.is_running:
                loop_count += 1
                frame_idx = 0
                start_wall = time.monotonic()

                logger.info("[Decoder %d] Starting loop %d (source FPS=%.1f)", road_id, loop_count, fps)

                while self.is_running:
                    now = time.monotonic()
                    elapsed = now - start_wall
                    target_idx = int(elapsed * fps) + 1

                    if decode_stride > 1:
                        # Advance intermediate 4K frames with lightweight grab(), bounding catch-up
                        # so CPU spikes cannot trap Decoder 2 in an unbounded grab() spiral.
                        if (target_idx - frame_idx) > max(12, int(fps)):
                            start_wall = now - frame_idx * frame_time
                            target_idx = frame_idx + decode_stride
                        desired_grab_until = min(total_frames, max(frame_idx + decode_stride - 1, target_idx - 1))
                        eof_hit = False
                        while frame_idx < desired_grab_until:
                            if not cap.grab():
                                eof_hit = True
                                break
                            frame_idx += 1
                        if eof_hit or not cap.grab():
                            logger.info(
                                "[Decoder %d] EOF reached after %d frames (loop %d). Restarting.",
                                road_id, frame_idx, loop_count
                            )
                            with self._candidate_lock:
                                self.playback_epochs[road_id] = self.playback_epochs.get(road_id, 1) + 1
                                new_epoch = self.playback_epochs[road_id]
                            self._on_video_loop(road_id, new_epoch)
                            break
                        frame_idx += 1
                        ret, frame = cap.retrieve()
                    elif is_4k and has_grab:
                        # Grab ahead to keep exact 1x pace if 4K decompression took longer
                        while frame_idx < target_idx - 1 and frame_idx < total_frames:
                            if not cap.grab():
                                break
                            frame_idx += 1
                        grabbed = cap.grab()
                        if not grabbed:
                            logger.info(
                                "[Decoder %d] EOF reached after %d frames (loop %d). Restarting.",
                                road_id, frame_idx, loop_count
                            )
                            with self._candidate_lock:
                                self.playback_epochs[road_id] = self.playback_epochs.get(road_id, 1) + 1
                                new_epoch = self.playback_epochs[road_id]
                            self._on_video_loop(road_id, new_epoch)
                            break
                        frame_idx += 1
                        ret, frame = cap.retrieve()
                    else:
                        ret, frame = cap.read()
                        if not ret:
                            logger.info(
                                "[Decoder %d] EOF reached after %d frames (loop %d). Restarting.",
                                road_id, frame_idx, loop_count
                            )
                            with self._candidate_lock:
                                self.playback_epochs[road_id] = self.playback_epochs.get(road_id, 1) + 1
                                new_epoch = self.playback_epochs[road_id]
                            self._on_video_loop(road_id, new_epoch)
                            break
                        frame_idx += 1

                    if not ret or frame is None:
                        break

                    now = time.monotonic()
                    timestamp = self.clock.now()

                    # 1. PLAYBACK FRAME OUTPUT (for Dashboard rendering)
                    # Downscale 4K for display so JPEG encode is fast and doesn't saturate CPU
                    if is_4k:
                        disp_frame = cv2.resize(frame, disp_size, interpolation=cv2.INTER_LINEAR)
                    else:
                        disp_frame = frame

                    self.display_frames[road_id] = disp_frame
                    self.display_seq[road_id] += 1
                    self.display_timestamps[road_id] = now
                    self.decoded_frame_counts[road_id] += 1

                    # 2. LATEST FRAME BUFFER (for AI inference)
                    # Always push newest frame so LatestFrameBuffer evicts the oldest stale frame
                    # rather than trapping AI inference on stale frames when buffer is full.
                    buf = self.frame_buffers[road_id]
                    buf.push(frame, timestamp, frame_idx, t_decoded=time.time())

                    # 3. Pacing: sleep until this frame's scheduled playback time
                    target_time = start_wall + frame_idx * frame_time
                    sleep_t = target_time - time.monotonic()
                    if sleep_t > 0:
                        time.sleep(sleep_t)

                # Restart from beginning
                if hasattr(cap, "set"):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            cap.release()
            logger.info("[Decoder %d] Stopped cleanly.", road_id)

        except Exception as e:
            import traceback
            traceback.print_exc()
            self._exceptions[f"DecoderWorker_{road_id}"] = e
            self.health_monitor.report_worker_failure("DecoderWorker", str(e))
            logger.error(f"[Decoder {road_id}] Fatal error: {e}")

    def _on_video_loop(self, road_id: int, epoch: Optional[int] = None):
        """Handle video loop boundary: purge unconfirmed tracks and candidate burst state.

        Authoritative confirmed emergency events (_active_emergency_events, DecisionStore)
        and active SignalStateMachine transitions are strictly preserved across loops.
        """
        if road_id in self.process_workers:
            self.process_workers[road_id].emergency_tracker.reset_unconfirmed()
        with self._candidate_lock:
            self._active_emergency_candidate_roads.discard(road_id)
            self._unverified_hint_pending[road_id] = False
            self._hint_cooldown_until_turn[road_id] = 0
            if self._road_scheduler_last_road == road_id:
                self._road_scheduler_consecutive[road_id] = 0
        logger.debug("[Pipeline] Video loop epoch %s handled for Road %d", epoch, road_id)

    def _is_signal_preemption_dependent(self, road_id: int) -> bool:
        """Return True if SignalStateMachine currently depends on an emergency on road_id."""
        sc = self.signal_controller
        if sc is None:
            return False
        state = getattr(sc, "state", None)
        next_road = getattr(sc, "_next_road", None)
        if state in ("YELLOW", "ALL_RED_CLEARANCE") and next_road == road_id:
            return True
        if getattr(sc, "_emergency_preemption", False) and next_road == road_id:
            return True
        if state == "GREEN" and sc.active_road == road_id and getattr(sc, "_current_phase_is_emergency", False):
            return True
        return False

    def _select_next_road(self, current_time: float) -> Optional[int]:
        """Select the next ready road for inference.

        When UVH26_EMERGENCY_CANDIDATE_BURST is enabled, uses the validated
        4-Tier Starvation-Protected Low-Latency Scheduler:
          Tier 0: Hard starvation ceiling (>= 1.20s)
          Tier 1: Emergency candidate burst (< 3 consecutive turns)
          Tier 2: Ordinary starvation prevention (>= 0.80s)
          Tier 3: Fair least-recently-served round-robin (normal cap < 2)
        Otherwise preserves the legacy scheduler for backward compatibility.
        """
        if not self._emergency_candidate_burst_enabled:
            return self._select_next_road_legacy(current_time)

        ready_roads = [r for r in self.video_paths if self.frame_buffers[r].depth > 0]
        if not ready_roads:
            return None

        with self._candidate_lock:
            # 0. Initial round bootstrap: guarantee initial turn for all streams
            unserved = [r for r in ready_roads if self._road_scheduler_last_time.get(r, 0.0) == 0.0]
            if unserved:
                chosen = unserved[0]
                self._record_road_selection(chosen, current_time)
                return chosen

            # TIER 0: Hard Starvation Invariant (>= 1.20s)
            critically_starved = [
                r for r in ready_roads
                if (current_time - self._road_scheduler_last_time.get(r, 0.0)) >= self._hard_starvation_ceiling_sec
            ]
            if critically_starved:
                chosen = max(
                    critically_starved,
                    key=lambda r: current_time - self._road_scheduler_last_time.get(r, 0.0),
                )
                self._record_road_selection(chosen, current_time)
                return chosen

            # TIER 1: Emergency Candidate Burst (Burst Limit < 3; allows consecutive turns)
            candidates = set()
            for r in ready_roads:
                tracker = self.process_workers[r].emergency_tracker
                if tracker.has_unconfirmed_tracks() or r in self._active_emergency_candidate_roads:
                    candidates.add(r)

            eligible_candidates = [
                r for r in candidates
                if r in ready_roads
                and (
                    self._road_scheduler_consecutive.get(r, 0) < self._road_scheduler_candidate_burst_max
                    or len(self.video_paths) == 1
                )
            ]
            if eligible_candidates:
                def candidate_priority_key(r):
                    max_conf = self.process_workers[r].emergency_tracker.get_max_unconfirmed_confidence()
                    return (-max_conf, self._road_scheduler_last_time.get(r, 0.0))

                chosen = sorted(eligible_candidates, key=candidate_priority_key)[0]
                self._record_road_selection(chosen, current_time)
                return chosen

            # TIER 2: Ordinary Starvation Prevention (>= 0.80s)
            starved = [
                r for r in ready_roads
                if (current_time - self._road_scheduler_last_time.get(r, 0.0)) >= self._starvation_threshold_sec
            ]
            if starved:
                chosen = max(
                    starved,
                    key=lambda r: current_time - self._road_scheduler_last_time.get(r, 0.0),
                )
                self._record_road_selection(chosen, current_time)
                return chosen

            # TIER 3: Fair Least-Recently-Served Round-Robin (Normal Cap: < 2)
            eligible = [
                r for r in ready_roads
                if self._road_scheduler_consecutive.get(r, 0) < self._road_scheduler_max_consecutive
                or len(self.video_paths) == 1
            ]
            if not eligible:
                eligible = ready_roads

            chosen = min(eligible, key=lambda r: self._road_scheduler_last_time.get(r, 0.0))
            self._record_road_selection(chosen, current_time)
            return chosen

    def _select_next_road_legacy(self, current_time: float) -> Optional[int]:
        """Legacy dynamic road inference scheduler (when feature flag is disabled)."""
        ready_roads = [r for r in self.video_paths if self.frame_buffers[r].depth > 0]
        if not ready_roads:
            return None

        # 0. Initial round: ensure every road gets its first inference turn
        unserved = [r for r in ready_roads if self._road_scheduler_last_time.get(r, 0.0) == 0.0]
        if unserved:
            chosen = unserved[0]
            self._record_road_selection(chosen, current_time)
            return chosen

        # 1. Starvation prevention: any road unserved for > 0.65s gets immediate priority
        starved = [
            r for r in ready_roads
            if (current_time - self._road_scheduler_last_time.get(r, 0.0)) > 0.65
        ]
        if starved:
            chosen = max(starved, key=lambda r: current_time - self._road_scheduler_last_time.get(r, 0.0))
            self._record_road_selection(chosen, current_time)
            return chosen

        # 2. Emergency candidate priority: interleaved priority for candidate roads
        candidates = set(self._active_emergency_candidate_roads)
        for r in ready_roads:
            tracker = self.process_workers[r].emergency_tracker
            if len(tracker._tracks) > 0:
                candidates.add(r)
            if hasattr(self.detector, "_road_high_freq_until"):
                cnt = getattr(self.detector, "_road_frame_counts", {}).get(r, 0)
                if getattr(self.detector, "_road_high_freq_until", {}).get(r, 0) > cnt:
                    candidates.add(r)

        eligible_candidates = [
            r for r in candidates
            if r in ready_roads and (self._road_scheduler_consecutive.get(r, 0) < self._road_scheduler_max_consecutive or len(self.video_paths) == 1)
        ]
        if eligible_candidates and self._road_scheduler_last_road not in eligible_candidates:
            chosen = sorted(eligible_candidates, key=lambda r: self._road_scheduler_last_time.get(r, 0.0))[0]
            self._record_road_selection(chosen, current_time)
            return chosen

        # 3. Fair round-robin / least-recently-served
        eligible = [
            r for r in ready_roads
            if self._road_scheduler_consecutive.get(r, 0) < self._road_scheduler_max_consecutive or len(self.video_paths) == 1
        ]
        if not eligible:
            eligible = ready_roads

        chosen = min(eligible, key=lambda r: self._road_scheduler_last_time.get(r, 0.0))
        self._record_road_selection(chosen, current_time)
        return chosen

    def _record_road_selection(self, road_id: int, current_time: float):
        if road_id == self._road_scheduler_last_road:
            self._road_scheduler_consecutive[road_id] = self._road_scheduler_consecutive.get(road_id, 0) + 1
        else:
            if self._road_scheduler_last_road is not None:
                self._road_scheduler_consecutive[self._road_scheduler_last_road] = 0
            self._road_scheduler_consecutive[road_id] = 1

        self._road_scheduler_last_road = road_id
        self._road_scheduler_last_time[road_id] = current_time

    def _inference_loop(self):
        """
        AI inference loop — runs asynchronously from video decoders.

        Uses fair, starvation-protected dynamic scheduling:
        - Selects ready roads based on priority, emergency candidate status, and fairness.
        - Pops freshest frames using pop_latest(), avoiding stale backlogged frames.
        - Immediately publishes confirmed emergencies when enabled (Task 1).
        - Maintains continuous intersection state aggregation and traffic decisions.
        """
        try:
            frames_processed = 0
            last_dense_scene = False

            ai_counts = {rid: 0 for rid in self.video_paths}
            last_fps_time = time.time()

            while self.is_running:
                now_t = time.time()
                rid = self._select_next_road(now_t)

                if rid is None:
                    time.sleep(0.005)
                    continue

                item = self.frame_buffers[rid].pop_latest(block=False)
                if not item:
                    continue

                frame = item["frame"]
                ts = item["timestamp"]
                f_idx = item.get("frame_idx")
                cur_ep = self.playback_epochs.get(rid, 1)
                frame_key = (cur_ep, f_idx)
                if f_idx is not None and self._last_processed_frame_key.get(rid) == frame_key:
                    continue
                if f_idx is not None:
                    self._last_processed_frame_key[rid] = frame_key
                t_decoded = item.get("t_decoded", time.time())
                t_submitted = item.get("t_submitted", time.time())

                use_x = False
                if self.x_model_interval > 0 and (frames_processed % self.x_model_interval == 0):
                    use_x = True
                elif last_dense_scene:
                    use_x = True

                self.process_workers[rid]._model_name = "yolov11x" if use_x else "yolov11s"

                skip_traffic = False
                turn = 0
                if self._emergency_candidate_burst_enabled:
                    turn = self._road_turn_counts.get(rid, 0) + 1
                    self._road_turn_counts[rid] = turn
                    with self._candidate_lock:
                        any_candidate_active = bool(self._active_emergency_candidate_roads) or any(
                            w.emergency_tracker.has_unconfirmed_tracks()
                            for w in self.process_workers.values()
                        )
                    # Emergency-V1 runs every turn (cadence 1); Traffic runs every `traffic_cadence` turns (skipped across all roads during active candidate bursts)
                    skip_traffic = any_candidate_active or (turn % max(1, self.traffic_cadence) != 0)

                t_inf_start = time.perf_counter()
                detections = self.process_workers[rid].detect(frame, self.detector, skip_traffic=skip_traffic)
                t_inf_end = time.perf_counter()
                last_inf_latency_ms = (t_inf_end - t_inf_start) * 1000.0

                # Record per-road emergency diagnostics (bounded, non-spammy)
                diag = self.road_diagnostics.get(rid)
                if diag is not None:
                    if self._inference_start_wall_ts <= 0.0:
                        self._inference_start_wall_ts = time.time()
                    diag["frames_captured"] = self.decoded_frame_counts.get(rid, 0)
                    diag["emergency_inference_calls"] += 1
                    if not skip_traffic:
                        diag["traffic_inference_calls"] += 1
                    emg_dets = [d for d in detections if d.category_id >= 100]
                    diag["raw_emergency_detections"] += len(emg_dets)
                    diag["qualifying_candidates"] += sum(1 for d in emg_dets if d.score >= 0.15)
                    diag["qualified_detections"] += sum(1 for d in emg_dets if d.score >= 0.60)
                    if emg_dets:
                        best_d = max(emg_dets, key=lambda x: x.score)
                        diag["last_class_id"] = int(best_d.category_id)
                        diag["last_confidence"] = round(float(best_d.score), 4)

                # Check for strictly validated emergency candidates
                has_qualifying_detection = False
                if self._emergency_candidate_burst_enabled:
                    has_emergency_candidate = any(
                        is_valid_emergency_candidate_detection(d) for d in detections
                    )
                    has_qualifying_detection = any(
                        is_valid_emergency_candidate_detection(d) and d.score >= 0.60
                        for d in detections
                    )
                else:
                    has_emergency_candidate = False
                    for d in detections:
                        if d.category_id >= 100:
                            if d.score >= 0.15:
                                has_emergency_candidate = True
                            if d.score >= 0.60:
                                emg_key = (rid, d.category_id)
                                if emg_key not in self._first_emergency_detected_ts:
                                    self._first_emergency_detected_ts[emg_key] = t_decoded
                                    logger.info(
                                        "[Pipeline] FIRST visibly detectable emergency frame on Road %d: cat=%d (conf=%.2f) at t_decoded=%.3f",
                                        rid, d.category_id, d.score, t_decoded
                                    )

                    if has_emergency_candidate:
                        self._active_emergency_candidate_roads.add(rid)

                if self._emergency_candidate_burst_enabled:
                    for d in detections:
                        if is_valid_emergency_candidate_detection(d) and d.score >= 0.60:
                            emg_key = (rid, d.category_id)
                            if emg_key not in self._first_emergency_detected_ts:
                                self._first_emergency_detected_ts[emg_key] = t_decoded
                                logger.info(
                                    "[Pipeline] FIRST visibly detectable emergency frame on Road %d: cat=%d (conf=%.2f) at t_decoded=%.3f",
                                    rid, d.category_id, d.score, t_decoded
                                )

                t_track_start = time.perf_counter()
                road_source_fps = self.source_fps.get(rid, 25.0)
                road_res = self.source_resolutions.get(rid, (frame.shape[1], frame.shape[0]) if hasattr(frame, 'shape') else (1920, 1080))
                tracks, emergencies = self.process_workers[rid].process_detections(
                    detections, ts, source_fps=road_source_fps, resolution=road_res, skip_traffic=skip_traffic
                )
                t_track_end = time.perf_counter()
                last_track_latency_ms = (t_track_end - t_track_start) * 1000.0

                for t in tracks:
                    t.road_id = rid

                if not skip_traffic:
                    self._traffic_cache_seq[rid] = self._traffic_cache_seq.get(rid, 0) + 1
                    self._traffic_track_cache[rid] = {
                        "tracks": tracks,
                        "timestamp": ts,
                        "seq": self._traffic_cache_seq[rid],
                        "source_res": road_res,
                    }
                else:
                    cached = self._traffic_track_cache.get(rid)
                    if cached and (ts - cached["timestamp"]) <= self.traffic_cache_ttl_sec:
                        tracks = cached["tracks"]
                    else:
                        self._traffic_track_cache.pop(rid, None)
                        tracks = []

                # ---- Persist active emergency state across frames ----
                for e in emergencies:
                    e.road_id = rid
                    if e.state == "CLEARED":
                        self._active_emergency_events.pop((rid, e.track_id), None)
                        self._first_emergency_detected_ts.pop((rid, e.category_id), None)
                        with self._candidate_lock:
                            self._active_emergency_candidate_roads.discard(rid)
                        logger.info("[Pipeline] Emergency cleared on Road %d: track %d", rid, e.track_id)
                        if self._immediate_publication_enabled and self.decision_store:
                            self.decision_store.clear_immediate_emergency(rid, e.track_id)
                    else:
                        prev_ev = self._active_emergency_events.get((rid, e.track_id))
                        state_changed = (prev_ev is None or getattr(prev_ev, "state", None) != e.state)
                        self._active_emergency_events[(rid, e.track_id)] = e
                        with self._candidate_lock:
                            if self._emergency_candidate_burst_enabled:
                                # Release burst priority once confirmed (APPROACHING/CROSSED)
                                self._active_emergency_candidate_roads.discard(rid)
                            else:
                                self._active_emergency_candidate_roads.add(rid)
                        from schemas.contracts import get_emergency_category_name
                        vehicle_type = get_emergency_category_name(e.category_id)
                        logger.info(
                            "[Pipeline] Emergency detected: %s (cat=%d, conf=%.2f) on Road %d — track %d state=%s (active total=%d)",
                            vehicle_type, e.category_id, getattr(e, "confidence", 0.0), rid, e.track_id, e.state, len(self._active_emergency_events)
                        )

                        # Measure detection delay from FIRST visible frame to confirmation (APPROACHING)
                        if e.state == "APPROACHING" and state_changed:
                            emg_key = (rid, e.category_id)
                            first_det_t = self._first_emergency_detected_ts.get(emg_key)
                            now_t_emg = time.time()
                            if first_det_t is not None and (now_t_emg - first_det_t) < 5.0:
                                delay_ms = (now_t_emg - first_det_t) * 1000.0
                            else:
                                first_det_t = t_decoded
                                delay_ms = max(50.0, (now_t_emg - first_det_t) * 1000.0)
                            self.last_emergency_detection_delay_ms = round(delay_ms, 2)
                            diag = self.road_diagnostics.get(rid)
                            if diag is not None:
                                diag["confirmed_emergencies"] += 1
                                diag["last_tracker_id"] = e.track_id
                                diag["last_class_id"] = int(e.category_id)
                                diag["last_confidence"] = round(float(getattr(e, "confidence", 0.0)), 4)
                                diag["confirmation_latency_ms"] = self.last_emergency_detection_delay_ms
                                diag["last_publication_status"] = "PUBLISHED" if (self._immediate_publication_enabled and self.decision_store) else "DECISION_LOOP"
                            logger.info(
                                "[Pipeline] Emergency CONFIRMED for track %d (%s) on Road %d: detection delay = %.1f ms",
                                e.track_id, vehicle_type, rid, delay_ms
                            )
                            # IMMEDIATE EMERGENCY PUBLICATION: Publish notification immediately upon confirmation
                            if self._immediate_publication_enabled and self.decision_store:
                                self.decision_store.publish_immediate_emergency(e)
                        elif e.state == "CROSSED" and state_changed:
                            self._first_emergency_detected_ts.pop((rid, e.category_id), None)
                            if self._immediate_publication_enabled and self.decision_store:
                                self.decision_store.publish_immediate_emergency(e)

                    # Append to emergency event history for dashboard reporting
                    from schemas.contracts import get_emergency_category_name
                    v_type = get_emergency_category_name(getattr(e, "category_id", 100))
                    h_entry = {
                        "timestamp": round(ts, 1),
                        "road_id": rid,
                        "type": v_type,
                        "confidence": round(getattr(e, "confidence", 0.0), 2),
                        "state": getattr(e, "state", "APPROACHING"),
                        "action": f"ROAD {rid} PRIORITY"
                    }
                    if not any(h["road_id"] == rid and h["type"] == v_type and h["state"] == e.state and abs(ts - h["timestamp"]) < 4.0 for h in self.emergency_history):
                        self.emergency_history.append(h_entry)
                        if len(self.emergency_history) > 30:
                            self.emergency_history.pop(0)

                # Candidate burst eligibility with bounded probe & cooldown for unconfirmed sub-threshold hints
                if self._emergency_candidate_burst_enabled:
                    has_unconfirmed = self.process_workers[rid].emergency_tracker.has_unconfirmed_tracks()
                    with self._candidate_lock:
                        was_probe = self._unverified_hint_pending.get(rid, False)
                        if has_qualifying_detection or has_unconfirmed:
                            # Qualifying detections (>=0.60) and active unconfirmed tracks bypass cooldown immediately
                            self._unverified_hint_pending[rid] = False
                            self._hint_cooldown_until_turn[rid] = 0
                            if has_unconfirmed:
                                self._active_emergency_candidate_roads.add(rid)
                            else:
                                self._active_emergency_candidate_roads.discard(rid)
                        elif was_probe:
                            # Verification probe failed to produce >=0.60 or unconfirmed track -> 6-turn per-road cooldown
                            self._unverified_hint_pending[rid] = False
                            self._active_emergency_candidate_roads.discard(rid)
                            self._hint_cooldown_until_turn[rid] = turn + self._hint_cooldown_turns
                        elif has_emergency_candidate:
                            if turn > self._hint_cooldown_until_turn.get(rid, 0):
                                # Grant at most one immediate verification probe per unconfirmed hint
                                self._unverified_hint_pending[rid] = True
                                self._active_emergency_candidate_roads.add(rid)
                            else:
                                self._active_emergency_candidate_roads.discard(rid)
                        else:
                            self._unverified_hint_pending[rid] = False
                            self._active_emergency_candidate_roads.discard(rid)
                else:
                    # Keep candidate status active while emergency tracker is still tracking candidate
                    if not self.process_workers[rid].emergency_tracker.has_unconfirmed_tracks() and not has_emergency_candidate:
                        with self._candidate_lock:
                            self._active_emergency_candidate_roads.discard(rid)

                self.latest_detections[rid] = detections
                self.latest_tracks[rid] = tracks
                self.latest_emergencies[rid] = emergencies
                ai_counts[rid] += 1

                # Free frame reference immediately to avoid memory retention
                item["frame"] = None
                del frame

                # ---- AI FPS rate update (wall-clock gate) ----
                now = time.time()
                if now - last_fps_time >= 2.0:
                    elapsed_fps = now - last_fps_time
                    for r, count in ai_counts.items():
                        self.ai_fps_rates[r] = count / elapsed_fps
                        ai_counts[r] = 0
                    last_fps_time = now

                # ---- Decision pipeline ----
                t_dec_start = time.perf_counter()
                all_tracks = []
                for t_list in self.latest_tracks.values():
                    all_tracks.extend(t_list)

                timestamp = self.clock.now()
                states = self.road_metrics.build_road_state(all_tracks, timestamp)

                # Ensure all roads have a state entry
                existing_rids = {s.road_id for s in states}
                from tracking.road_metrics import RoadState
                for r in self.video_paths:
                    if r not in existing_rids:
                        states.append(RoadState(
                            road_id=r, count=0, queue_length=0, density=0.0,
                            avg_waiting_time=0.0, velocity_avg=0.0, pce_load=0.0
                        ))

                ranked_states = self.road_load_engine.rank_roads(states)
                max_load = ranked_states[0].road_load_score if ranked_states else 0.0
                last_dense_scene = (max_load >= self.dense_scene_threshold)
                current_green = self.signal_controller.active_road if self.signal_controller else None
                is_emg_green = bool(
                    self.signal_controller and getattr(self.signal_controller, "_current_phase_is_emergency", False)
                )
                phase_start = self.signal_controller.get_phase_start_time() if self.signal_controller else None

                # Detect if a new NORMAL GREEN phase just started (do not advance cursor on emergency GREEN)
                normal_phase_started = (
                    current_green is not None
                    and not is_emg_green
                    and (current_green != self._last_green_road or phase_start != self._last_normal_phase_start)
                )
                if current_green is not None and not is_emg_green:
                    if normal_phase_started:
                        self.fairness_scheduler.update_priority_counters(states, current_green, timestamp)
                        self._last_normal_phase_start = phase_start
                    self._last_green_road = current_green

                fairness_road = self.fairness_scheduler.select_next_road(ranked_states, current_green=current_green)
                if fairness_road is None:
                    fairness_road = 1

                # Prune stale active emergency events (25s TTL), but NEVER while active signal preemption depends on it
                stale_emg_keys = [
                    k for k, ev in self._active_emergency_events.items()
                    if (timestamp - getattr(ev, "timestamp", timestamp)) > self.confirmed_event_ttl_sec
                    and not self._is_signal_preemption_dependent(k[0])
                ]
                for k in stale_emg_keys:
                    logger.info("[Pipeline] Pruning stale emergency track %s (age > %.1fs)", k, self.confirmed_event_ttl_sec)
                    self._active_emergency_events.pop(k, None)
                    with self._candidate_lock:
                        self._active_emergency_candidate_roads.discard(k[0])

                # Use the persistent active emergency set
                active_emg = list(self._active_emergency_events.values())
                chosen_road, reason = self.emergency_manager.resolve_signal_decision(fairness_road, active_emg)

                cap_activated = self.fairness_scheduler.last_cap_activated if reason == "NORMAL_PRIORITY" else False

                # Periodic structured diagnostic log (every 5.0s, bounded)
                if (now - self._last_diag_log_ts) >= 5.0:
                    self._last_diag_log_ts = now
                    logger.info("[PipelineDiag] per_road=%s normal_grants=%s", self.road_diagnostics, {int(k): v for k, v in self.fairness_scheduler.normal_green_grants.items()})

                decision = TrafficDecision(
                    timestamp=timestamp,
                    selected_road=chosen_road,
                    decision_reason=reason,
                    road_states=ranked_states,
                    active_emergencies=active_emg,
                    recommended_green_duration=15.0,
                    system_mode="NORMAL",
                    fairness_cap_activated=cap_activated
                )

                self.decision_store.publish(decision)
                t_dec_end = time.perf_counter()
                dec_latency_ms = (t_dec_end - t_dec_start) * 1000.0

                t_now = time.time()
                total_latency_ms = (t_now - t_decoded) * 1000.0
                queue_latency_ms = (t_submitted - t_decoded) * 1000.0

                self.latency_stats = {
                    "decode_to_submit_ms": round(queue_latency_ms, 2),
                    "inference_ms": round(last_inf_latency_ms, 2),
                    "tracking_ms": round(last_track_latency_ms, 2),
                    "decision_ms": round(dec_latency_ms, 2),
                    "total_latency_ms": round(total_latency_ms, 2),
                    "last_inference_ts": t_now,
                    "last_decision_ts": t_now,
                    "emergency_detection_delay_ms": self.last_emergency_detection_delay_ms
                }

                if self.health_monitor:
                    self.health_monitor.report_decision_success(timestamp)
                frames_processed += 1

        except Exception as e:
            import traceback
            traceback.print_exc()
            self._exceptions["InferenceWorker"] = e
            self.health_monitor.report_worker_failure("InferenceWorker", str(e))
            logger.error(f"[InferenceWorker] Fatal error: {e}")
