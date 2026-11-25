EMERGENCY_CLASS_OFFSET = 100
MIN_EMERGENCY_CONFIDENCE = 0.6

# Phase 7 Signal Timings
GREEN_MIN_SEC = 15.0
NORMAL_MAX_GREEN_SEC = 15.0   # Normal roads: max 15 seconds green
EMERGENCY_MAX_GREEN_SEC = 30.0  # Emergency road: max 30 seconds green
GREEN_MAX_SEC = NORMAL_MAX_GREEN_SEC  # Alias for backward compat (= 15.0)
YELLOW_SEC = 3.0
ALL_RED_CLEARANCE_SEC = 2.0

ROAD_LOAD_WEIGHTS = {
    'pce': 0.35,
    'queue': 0.25,
    'waiting': 0.20,
    'congestion': 0.20
}

import math
assert ROAD_LOAD_WEIGHTS == {'pce': 0.35, 'queue': 0.25, 'waiting': 0.20, 'congestion': 0.20}, \
    "ROAD_LOAD_WEIGHTS must exactly match Phase 0 spec"
assert math.isclose(sum(ROAD_LOAD_WEIGHTS.values()), 1.0, abs_tol=1e-5), \
    "ROAD_LOAD_WEIGHTS must sum to 1.0 (Phase 0 spec)"
