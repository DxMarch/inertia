# Adapted from the contestant starter template:
# https://github.com/Zakee47/cognition-grand-prix-contestant-template/blob/b03340c80fa4426d79a4a534d29c8717a916f951/participants/cv_planner.py

"""Camera geometry and speed planning for the official solo time trial."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from simulation.grand_prix.policy import Action, Observation

_DISTANCES = np.arange(1.0, 10.25, 0.25)
_LATERAL = np.linspace(-7.0, 7.0, 561)
_HALF_WIDTH = 1.1


@dataclass(frozen=True)
class PlannerParams:
    max_speed: float = 6.8
    lateral_accel: float = 4.2
    braking: float = 3.4
    reaction_s: float = 0.25
    lookahead_base: float = 0.90
    lookahead_gain: float = 0.16
    lookahead_min: float = 1.0
    lookahead_max: float = 1.75
    braking_buffer: float = 0.6
    terminal_speed: float = 1.6
    steer_clamp: float = 0.4


DEFAULT_PARAMS = PlannerParams(
    max_speed=7.8097,
    lateral_accel=6.6278,
    braking=4.77,
    reaction_s=0.12,
    lookahead_base=0.9118,
    lookahead_gain=0.1711,
    lookahead_min=1.1068,
    lookahead_max=2.0536,
    braking_buffer=0.6832,
    terminal_speed=1.6477,
    steer_clamp=0.3722,
)


def pool_frame(frame: np.ndarray) -> np.ndarray:
    """Keep CPU-rendered frames intact and average Godot RGB over 2×2 blocks."""
    if frame.shape == (120, 160, 3):
        return frame
    if frame.shape != (240, 320, 3):
        raise ValueError(f"unsupported camera shape: {frame.shape}")
    pooled = frame.reshape(120, 2, 160, 2, 3).mean(axis=(1, 3), dtype=np.float32)
    return np.asarray(np.rint(pooled), dtype=np.uint8)


@lru_cache(maxsize=4)
def _ground_pixels(
    height: int, width: int, hfov_deg=100, pitch_deg=8, camera_height=0.20, camera_forward=0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    focal = width / (2 * math.tan(math.radians(hfov_deg / 2)))
    pitch = math.radians(pitch_deg)
    distance = _DISTANCES - camera_forward
    depth = distance * math.cos(pitch) + camera_height * math.sin(pitch)
    rows = height / 2 + focal * (camera_height * math.cos(pitch) - distance * math.sin(pitch)) / depth
    cols = width / 2 - focal * _LATERAL[None, :] / depth[:, None]
    visible = (cols >= 0) & (cols < width) & (rows[:, None] >= 0) & (rows[:, None] < height)
    return np.clip(rows.astype(int), 0, height - 1), np.clip(cols.astype(int), 0, width - 1), visible


def _centerline(
    frame: np.ndarray, calibration=(), *, max_distance: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    rows, cols, visible = _ground_pixels(*frame.shape[:2], *calibration)
    if max_distance is not None:
        count = int(np.searchsorted(_DISTANCES, max_distance, side="left")) + 1
        rows, cols, visible = rows[:count], cols[:count], visible[:count]
    samples = frame[rows[:, None], cols].astype(np.int16)
    red, green, blue = samples.transpose(2, 0, 1)
    road = visible & (np.abs(red - green) <= 23) & (np.abs(blue - green) <= 26)
    road &= (green >= 14) & (green <= 245)

    centers: list[float] = []
    previous = 0.0
    for strip, in_view in zip(road, visible, strict=True):
        edges = np.flatnonzero(np.diff(strip, prepend=False, append=False))
        gaps = edges[2::2] - edges[1:-1:2]
        join = np.flatnonzero(gaps <= 5)
        edges = np.delete(edges, np.ravel(np.column_stack((2 * join + 1, 2 * join + 2))))
        lows = _LATERAL[edges[::2]]
        highs = _LATERAL[edges[1::2] - 1]
        broad = highs - lows >= 0.35
        lows, highs = lows[broad], highs[broad]
        if not len(lows):
            break
        gap = np.maximum(lows - previous, previous - highs)
        index = np.argmin(gap + 0.15 * np.abs((lows + highs) / 2 - previous))
        if gap[index] > 0.4:
            break
        low, high = lows[index], highs[index]
        first, last = _LATERAL[in_view][[0, -1]]
        if low == first and high == last:
            minimum_center = high - _HALF_WIDTH
            maximum_center = low + _HALF_WIDTH
            center = np.clip(previous, minimum_center, maximum_center) if minimum_center <= maximum_center else previous
        elif low == first:
            center = high - _HALF_WIDTH
        elif high == last:
            center = low + _HALF_WIDTH
        else:
            center = (low + high) / 2
        if centers and abs(center - previous) > 0.65:
            break
        centers.append(center)
        previous = center
    return _DISTANCES[: len(centers)], np.asarray(centers)


def _target_speed(x: np.ndarray, y: np.ndarray, current_speed: float, params: PlannerParams) -> float:
    # Curvature from triples of projected centers spaced one metre apart.
    dx = np.diff(x[::4])
    dy = np.diff(y[::4])
    lengths = np.hypot(dx, dy)
    headings = np.arctan2(dy, dx)
    curvature = np.abs(np.diff(headings)) / ((lengths[:-1] + lengths[1:]) / 2)
    limits = np.sqrt(params.lateral_accel / np.maximum(curvature, 1e-4))
    distance = np.r_[x[::4][1:-1], x[-1]]
    limits = np.r_[limits, params.terminal_speed if x[-1] < _DISTANCES[-1] else params.max_speed]
    available = np.maximum(0.0, distance - max(0.0, current_speed) * params.reaction_s - params.braking_buffer)
    return float(min(params.max_speed, np.min(np.sqrt(limits**2 + 2 * params.braking * available))))


class Driver:
    camera_calibration = ()

    def __init__(self, params: PlannerParams = DEFAULT_PARAMS) -> None:
        self.params = params

    def drive(self, observation: Observation) -> Action:
        frame = observation.frame
        if frame.shape == (240, 320, 3):
            frame = pool_frame(frame)
        x, y = _centerline(frame, self.camera_calibration)
        if not len(x):
            return Action(0.0, 0.0)
        params = self.params
        lookahead = np.clip(
            params.lookahead_base + params.lookahead_gain * observation.speed_mps,
            params.lookahead_min,
            params.lookahead_max,
        )
        forward = min(lookahead, x[-1])
        lateral = float(np.interp(forward, x, y))
        curvature = 2 * lateral / (forward**2 + lateral**2)
        steer = float(np.clip(math.atan(0.33 * curvature), -params.steer_clamp, params.steer_clamp))
        local_limit = math.sqrt(params.lateral_accel / max(abs(curvature), 1e-4))
        speed = min(local_limit, _target_speed(x, y, observation.speed_mps, params))
        return Action(steer, speed)


drive = Driver().drive
