"""
tracking/road_assignment.py
===========================
Assigns a RoadId to a Track based on which ROI polygon contains the track's
bottom-center point.

Design decisions
----------------
* Uses the BOTTOM-CENTER of the bounding box (not centroid) for point-in-polygon
  testing.  For perspective camera views of ground vehicles the bottom edge of
  the bbox corresponds to the vehicle's road contact point — far more reliable
  than the centroid which may float above the road surface.

* Shapely is used for polygon geometry (installed as a project dependency).
  A pure-Python fallback ray-casting implementation is included in case Shapely
  is somehow unavailable at runtime.

* Overlap conflict rule: if the bottom-center falls inside two (or more)
  overlapping polygons (ROI misconfiguration), we assign to the polygon with
  the SMALLEST AREA (most specific region wins) and log a WARNING.  We never
  crash on misconfiguration.

* No match → returns None.  Callers MUST treat None as "excluded from
  road-level analytics" — do not silently default to ROAD_1.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Union

import yaml

from schemas.contracts import RoadId

logger = logging.getLogger(__name__)

# Try Shapely; fall back gracefully
try:
    from shapely.geometry import Point, Polygon as ShapelyPolygon
    _SHAPELY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _SHAPELY_AVAILABLE = False
    logger.warning(
        "shapely not available — road_assignment will use pure-Python "
        "ray-casting.  Install shapely for better performance."
    )


# ---------------------------------------------------------------------------
# Pure-Python ray-casting fallback
# ---------------------------------------------------------------------------

def _ray_cast_contains(polygon: list[list[float]], px: float, py: float) -> bool:
    """Return True if point (px, py) is inside the polygon (ray-casting)."""
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


# ---------------------------------------------------------------------------
# ROI polygon loading
# ---------------------------------------------------------------------------

# Internal cache so we only build Shapely objects once per yaml path.
_polygon_cache: dict[str, dict[int, object]] = {}


def load_roi_polygons(yaml_path: str) -> dict[int, object]:
    """Load roads.yaml and return a dict mapping road-int → Shapely Polygon
    (or raw coordinate list when Shapely is unavailable).

    The returned dict is cached by yaml_path so repeated calls are free.
    """
    global _polygon_cache
    if yaml_path in _polygon_cache:
        return _polygon_cache[yaml_path]

    with open(yaml_path, "r") as fh:
        cfg = yaml.safe_load(fh)

    roads_cfg = cfg.get("roads", {})
    result: dict[int, object] = {}

    for road_id_raw, road_def in roads_cfg.items():
        road_id_int = int(road_id_raw)
        coords = road_def["polygon"]   # list of [x, y]
        if _SHAPELY_AVAILABLE:
            result[road_id_int] = ShapelyPolygon(coords)
        else:
            result[road_id_int] = coords  # raw list for ray-casting

    _polygon_cache[yaml_path] = result
    return result


def invalidate_cache(yaml_path: Optional[str] = None):
    """Clear the polygon cache (useful in tests that create tmp yaml files)."""
    global _polygon_cache
    if yaml_path is None:
        _polygon_cache.clear()
    else:
        _polygon_cache.pop(yaml_path, None)


# ---------------------------------------------------------------------------
# assign_road
# ---------------------------------------------------------------------------

def assign_road(
    track,                     # Track dataclass — avoid circular import
    roi_polygons: dict,        # int → Shapely Polygon (or raw coords list)
) -> Optional[RoadId]:
    """Return the RoadId whose polygon contains the track's bottom-center point.

    Parameters
    ----------
    track        : a Track instance (schemas.contracts.Track)
    roi_polygons : mapping from road int → polygon object, as returned by
                   load_roi_polygons().

    Returns
    -------
    RoadId or None.  None means the point is outside every defined ROI.
    """
    x, y, w, h = track.bbox
    # Bottom-center: horizontally centered, vertically at the bottom edge
    bx = x + w / 2.0
    by = y + h

    # Collect all matching roads
    matches: list[tuple[int, float]] = []  # (road_id_int, polygon_area)

    for road_id_int, poly in roi_polygons.items():
        if _SHAPELY_AVAILABLE:
            pt = Point(bx, by)
            inside = poly.contains(pt) or poly.touches(pt)
            area = poly.area
        else:
            inside = _ray_cast_contains(poly, bx, by)
            # Approximate area via shoelace for raw coords
            coords = poly
            n = len(coords)
            area = abs(sum(
                coords[i][0] * coords[(i+1) % n][1] -
                coords[(i+1) % n][0] * coords[i][1]
                for i in range(n)
            )) / 2.0

        if inside:
            matches.append((road_id_int, area))

    if not matches:
        return None

    if len(matches) > 1:
        road_names = [f"ROAD_{r}" for r, _ in matches]
        logger.warning(
            "Track %d bottom-center (%.1f, %.1f) falls in multiple ROI polygons: %s. "
            "ROI misconfiguration detected — assigning to smallest-area polygon.",
            track.track_id, bx, by, road_names,
        )

    # Smallest-area polygon wins (most specific region)
    best_road_int = min(matches, key=lambda t: t[1])[0]

    try:
        return RoadId(best_road_int)
    except ValueError:
        logger.error(
            "Road id %d from roads.yaml has no corresponding RoadId enum value.",
            best_road_int,
        )
        return None
