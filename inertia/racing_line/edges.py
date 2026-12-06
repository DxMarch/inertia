"""Road edges seen by the camera, and the same edges predicted from the map.

Ground projection follows `inertia/perception/cv_planner.py` (100° FOV, 0.20 m
camera height, 8° pitch). Car frame: x forward, y left, metres.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from inertia.racing_line.track import Track

DISTANCES = np.arange(0.8, 6.01, 0.2)
LATERAL = np.linspace(-4.0, 4.0, 401)
_HFOV_DEG = 100.0
_PITCH_DEG = 8.0
_CAMERA_HEIGHT = 0.20


@lru_cache(maxsize=4)
def _ground_pixels(height: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    focal = width / (2 * math.tan(math.radians(_HFOV_DEG / 2)))
    pitch = math.radians(_PITCH_DEG)
    depth = DISTANCES * math.cos(pitch) + _CAMERA_HEIGHT * math.sin(pitch)
    rows = height / 2 + focal * (_CAMERA_HEIGHT * math.cos(pitch) - DISTANCES * math.sin(pitch)) / depth
    cols = width / 2 - focal * LATERAL[None, :] / depth[:, None]
    visible = (cols >= 0) & (cols < width) & (rows[:, None] >= 0) & (rows[:, None] < height)
    rows_i = np.clip(rows.astype(int), 0, height - 1)
    cols_i = np.clip(cols.astype(int), 0, width - 1)
    return np.broadcast_to(rows_i[:, None], cols_i.shape), cols_i, visible


def road_mask(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Grey (R ≈ G ≈ B) ground samples, per distance row and lateral column."""
    rows, cols, visible = _ground_pixels(*frame.shape[:2])
    samples = frame[rows, cols].astype(np.int16)
    red, green, blue = samples[..., 0], samples[..., 1], samples[..., 2]
    road = visible & (np.abs(red - green) <= 23) & (np.abs(blue - green) <= 26) & (green >= 14) & (green <= 245)
    return road, visible


@dataclass(frozen=True)
class RoadRuns:
    """Grey runs per distance row: lateral low/high edges and whether each edge is clipped by the view."""

    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]


def road_runs(frame: np.ndarray) -> RoadRuns:
    road, visible = road_mask(frame)
    step = LATERAL[1] - LATERAL[0]
    rows = []
    for k in range(len(DISTANCES)):
        edges = np.flatnonzero(np.diff(road[k].astype(np.int8), prepend=0, append=0))
        starts, ends = edges[::2], edges[1::2] - 1
        if len(starts) > 1:
            # Join runs split by small gaps (painted lines, noise).
            join = (starts[1:] - ends[:-1]) * step <= 0.12
            keep_start = np.r_[True, ~join]
            keep_end = np.r_[~join, True]
            starts, ends = starts[keep_start], ends[keep_end]
        in_view = np.flatnonzero(visible[k])
        if not len(in_view):
            rows.append((np.empty(0), np.empty(0), np.empty(0, bool), np.empty(0, bool)))
            continue
        rows.append((LATERAL[starts] - step / 2, LATERAL[ends] + step / 2, starts <= in_view[0], ends >= in_view[-1]))
    return RoadRuns(rows)


@dataclass(frozen=True)
class EdgeObservation:
    """Measured road centres (side 0) and single edges (side -1 right, +1 left) per distance row."""

    distances: np.ndarray
    laterals: np.ndarray
    sides: np.ndarray
    inset: float  # how far the visible grey road sits inside the map edges, per side

    def predict(self, right: np.ndarray, left: np.ndarray) -> np.ndarray:
        k = np.round((self.distances - DISTANCES[0]) / (DISTANCES[1] - DISTANCES[0])).astype(int)
        centre = (right[k] + left[k]) / 2
        return np.asarray(
            np.where(self.sides > 0, left[k] - self.inset, np.where(self.sides < 0, right[k] + self.inset, centre))
        )


def associate(
    runs: RoadRuns, right: np.ndarray, left: np.ndarray, inset: float, max_gap: float = 0.3
) -> EdgeObservation:
    """Pair each row's map road with the grey run nearest it.

    Renderers draw kerbs and lines differently, so the grey road can be narrower
    than the map. Rows with both edges in view give the road centre, which does
    not depend on that; they also update `inset`, used for rows with one edge.
    """
    distances: list[float] = []
    laterals: list[float] = []
    sides: list[int] = []
    insets: list[float] = []
    for k, (low, high, low_clipped, high_clipped) in enumerate(runs.rows):
        r, lft = right[k], left[k]
        if not len(low) or not (np.isfinite(r) and np.isfinite(lft)):
            continue
        centre = (r + lft) / 2
        gap = np.maximum(np.maximum(low - centre, centre - high), 0.0)
        best = int(np.argmin(gap))
        if gap[best] > max_gap:
            continue
        lo, hi = low[best], high[best]
        if not low_clipped[best] and not high_clipped[best]:
            if abs(hi - lo - (lft - r - 2 * inset)) > 0.5:
                continue
            distances.append(DISTANCES[k])
            laterals.append((lo + hi) / 2)
            sides.append(0)
            insets.append((lft - r - (hi - lo)) / 2)
        elif not low_clipped[best]:
            distances.append(DISTANCES[k])
            laterals.append(lo)
            sides.append(-1)
        elif not high_clipped[best]:
            distances.append(DISTANCES[k])
            laterals.append(hi)
            sides.append(1)
    if len(insets) >= 4:
        inset = float(np.clip(0.8 * inset + 0.2 * np.median(insets), -0.1, 0.5))
    return EdgeObservation(np.asarray(distances), np.asarray(laterals), np.asarray(sides, dtype=int), inset)


def predict_edges(track: Track, x: float, y: float, yaw: float, index: int) -> tuple[np.ndarray, np.ndarray]:
    """Map edges in the car frame at each of `DISTANCES`: (right, left) laterals, NaN if unseen."""
    n = len(track.s)
    span = np.arange(int(-1.5 / track.step_m), int(8.0 / track.step_m), 2)
    idx = (index + span) % n
    c, s = math.cos(yaw), math.sin(yaw)
    result = []
    for width, sign in ((track.w_right, -1.0), (track.w_left, 1.0)):
        ex = track.cx[idx] + sign * track.nx[idx] * width[idx] - x
        ey = track.cy[idx] + sign * track.ny[idx] * width[idx] - y
        fwd = c * ex + s * ey
        lat = -s * ex + c * ey
        result.append(_crossings(fwd, lat))
    return result[0], result[1]


def _crossings(fwd: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Lateral where the polyline first crosses each forward distance (NaN if it never does)."""
    a, b = fwd[:-1], fwd[1:]
    d = DISTANCES[:, None]
    hit = (a[None, :] <= d) & (b[None, :] > d)
    found = hit.any(axis=1)
    i = np.argmax(hit, axis=1)
    t = (DISTANCES - a[i]) / np.where(found, b[i] - a[i], 1.0)
    return np.where(found, lat[i] + t * (lat[i + 1] - lat[i]), np.nan)
