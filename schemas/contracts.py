"""
schemas/contracts.py
====================
Shared data-contract types for the UVH-26 4-way junction traffic system.

All other modules MUST import from here — do NOT redefine these types elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional, Literal, List, Dict

# ---------------------------------------------------------------------------
# Canonical Mappings
# ---------------------------------------------------------------------------

EMERGENCY_CATEGORY_MAPPING: Dict[int, str] = {
    100: "ambulance",
    101: "fire_engine",
    102: "police",
}

EMERGENCY_NAME_MAPPING: Dict[int, str] = {
    100: "Ambulance",
    101: "Fire Engine",
    102: "Police Vehicle",
}

TRAFFIC_CATEGORY_MAPPING: Dict[int, str] = {
    0: "Hatchback",
    1: "Sedan",
    2: "SUV",
    3: "MUV",
    4: "Bus",
    5: "Truck",
    6: "Three-wheeler",
    7: "Two-wheeler",
    8: "LCV",
    9: "Mini-bus",
    10: "Tempo-traveller",
    11: "Bicycle",
    12: "Van",
    13: "Others",
}

def get_emergency_category_name(category_id: int) -> str:
    """Resolve an emergency category ID (raw 0, 1, 2 or offset 100, 101, 102) to canonical string."""
    normalized = category_id if category_id >= 100 else category_id + 100
    return EMERGENCY_CATEGORY_MAPPING.get(normalized, f"unknown_{category_id}")

def get_emergency_display_name(category_id: int) -> str:
    """Resolve an emergency category ID to title-cased display name."""
    normalized = category_id if category_id >= 100 else category_id + 100
    return EMERGENCY_NAME_MAPPING.get(normalized, f"Unknown ({category_id})")

def get_vehicle_category_name(category_id: int) -> str:
    """Resolve any category ID to a readable vehicle class name."""
    if category_id >= 100:
        return get_emergency_display_name(category_id)
    return TRAFFIC_CATEGORY_MAPPING.get(category_id, "Vehicle")


# ---------------------------------------------------------------------------
# RoadId
# ---------------------------------------------------------------------------

class RoadId(IntEnum):
    """Identifies one of the four junction arms.

    Tracks whose bottom-center does not fall inside any configured ROI polygon 
    will have road_id = None. Analytics layers must EXCLUDE tracks with road_id=None 
    from road-level aggregations.
    """
    ROAD_1  = 1
    ROAD_2  = 2
    ROAD_3  = 3
    ROAD_4  = 4


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    """A single detector output bounding box (XYWH, native-resolution coords).

    Fields
    ------
    bbox        : [x, y, w, h] in pixels (top-left origin, native frame size)
    category_id : raw class index from the model; category_id >= 100 means
                  emergency vehicle (matches EMERGENCY_CLASS_OFFSET in constants.py)
    score       : detector confidence [0, 1]
    source      : model tag, e.g. "uvh26" or "emergency_v1"
    emergency   : convenience flag — True iff category_id >= 100
    """
    bbox:        list[float]          # [x, y, w, h]
    category_id: int
    score:       float
    source:      str
    emergency:   bool = field(default=False)

    @classmethod
    def from_dict(cls, d: dict) -> "Detection":
        """Convert a DualInferenceDetector raw-dict output to a typed Detection."""
        return cls(
            bbox        = d["bbox"],
            category_id = d["category_id"],
            score       = d["score"],
            source      = d.get("source", ""),
            emergency   = d.get("emergency", False),
        )


# ---------------------------------------------------------------------------
# Track
# ---------------------------------------------------------------------------

@dataclass
class Track:
    """A confirmed SORT track of a normal (non-emergency) vehicle.

    Fields
    ------
    track_id    : stable integer ID across frames while association succeeds
    bbox        : [x, y, w, h] of the current predicted/updated box
    category_id : category of the highest-scoring matched detection
    score       : score of the last matched detection
    velocity    : (vx, vy) rolling-average pixel-per-frame velocity
    road_id     : ROI assignment; None if bottom-center is outside all polygons
    """
    track_id:    int
    bbox:        list[float]               # [x, y, w, h]
    category_id: int
    score:       float
    velocity:    tuple[float, float] = field(default=(0.0, 0.0))
    road_id:     Optional[RoadId]    = field(default=None)


# ---------------------------------------------------------------------------
# EmergencyEvent
# ---------------------------------------------------------------------------

EmergencyState = Literal["APPROACHING", "CROSSED", "CLEARED"]


@dataclass
class EmergencyEvent:
    """A temporally-confirmed emergency-vehicle event on one junction arm.

    States
    ------
    APPROACHING : vehicle confirmed (≥3/5 frames) and inside its ROI polygon
    CROSSED     : vehicle's bottom-center has exited the ROI polygon
    CLEARED     : vehicle not matched for > 10 frames after being CROSSED
    """
    event_id:       int
    track_id:       int
    category_id:    int                   # [FORMAL EXTENSION] Replaces Phase 0 `vehicle_type`. Stores offset IDs (100, 101, 102).
    road_id:        Optional[RoadId]
    state:          EmergencyState
    bbox:           list[float]           # [FORMAL EXTENSION] For downstream HealthMonitor and UI visualization
    event:          str = "emergency_vehicle_detected"
    confidence:     float = 0.0
    timestamp:      float = 0.0           # [RESTORED] Crucial for Phase 7R TTL checks
    cleared_reason: Optional[str] = None  # "crossed_exit" | "track_lost" | None


# ---------------------------------------------------------------------------
# Signal Control types (Phase 7)
# ---------------------------------------------------------------------------

SignalState = Literal["RED", "GREEN", "YELLOW", "ALL_RED_CLEARANCE"]

@dataclass
class SignalStatus:
    """The current active state of the intersection signal controller."""
    active_state:       SignalState
    current_green_road: Optional[RoadId]
    target_road:        Optional[RoadId]
    phase_start_time:   float
    elapsed_time:       float


# ---------------------------------------------------------------------------
# System Health types  (Phase 2.5 central health monitor)
# ---------------------------------------------------------------------------

SystemMode = Literal["NORMAL", "DEGRADED", "EMERGENCY", "OFFLINE"]


@dataclass
class CameraStatus:
    """Live camera feed health."""
    connected:               bool
    last_frame_timestamp:    Optional[float]  # epoch seconds; None if never seen
    resolution:              Optional[tuple]  # (width, height) or None
    fps:                     float            # reported by frame scheduler


@dataclass
class ModelStatus:
    """Health of one inference model."""
    name:                 str
    loaded:               bool
    last_success_timestamp: Optional[float]  # epoch seconds; None if never succeeded
    consecutive_failures: int
    last_latency_ms:      Optional[float]


@dataclass
class SystemHealth:
    """Full system health snapshot - assembled by HealthMonitor.get_snapshot().

    ``system_mode`` is computed in EXACTLY ONE place: HealthMonitor.get_snapshot().
    No other module re-derives it.  Consumers must always call get_snapshot() or
    receive a SystemHealth reference - they must NOT re-implement the mode rules.
    """
    # --- Mode (single source of truth) ---
    system_mode:                    SystemMode
    degraded_reasons:               List[str]   # empty unless DEGRADED

    # --- Camera ---
    camera_status:                  CameraStatus

    # --- Models ---
    model_statuses:                 List[ModelStatus]  # one entry per known model
    active_inference_model:         str                # e.g. "yolov11s"

    # --- Frame / decision pipeline ---
    frame_drop_rate:                float              # [0.0, 1.0], rolling window
    queue_depth:                    int
    last_successful_frame_timestamp:  Optional[float]
    last_successful_decision_timestamp: Optional[float]
    frame_age_at_decision:          Optional[float]    # age of the frame when the decision was made

    # --- Emergency ---
    last_emergency_event:           Optional[object]   # EmergencyRecord | None


# ---------------------------------------------------------------------------
# Phase 4: RoadState
# ---------------------------------------------------------------------------

@dataclass
class RoadState:
    """Snapshot of traffic metrics for a single road."""
    road_id: RoadId
    count: int
    pce_load: float
    density: float
    queue_length: int
    avg_waiting_time: float
    velocity_avg: float
    congestion_level: float
    road_load_score: float = 0.0
    signal_state: str = "UNKNOWN"
    consecutive_priority_count: int = 0
    last_served_timestamp: float = 0.0
