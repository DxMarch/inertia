"""A map-aware teacher: pure pursuit on the centreline with a curvature speed limit.

It sees the car's true pose and the circuit, which the race driver never does,
so it is only for labelling local data (like the dataset's `map_reference`
teacher) and as a reference lap time on circuits we generate.
"""

import math
from dataclasses import dataclass

import numpy as np
from simulation.grand_prix.race import TrackGeometry

WHEELBASE_M = 0.33  # F1TENTH lf + lr


@dataclass(frozen=True)
class ExpertConfig:
    max_speed: float = 7.0
    lateral_accel: float = 4.5
    braking: float = 3.5
    lookahead_s: float = 0.35  # seconds of travel
    min_lookahead_m: float = 0.8
    max_steer: float = 0.4


class Expert:
    def __init__(self, centerline: np.ndarray, config: ExpertConfig | None = None) -> None:
        self.config = config or ExpertConfig()
        self.geometry = TrackGeometry(*centerline.T)
        g = self.geometry
        heading = np.arctan2(g.seg_dy, g.seg_dx)
        turn = (np.roll(heading, -1) - heading + np.pi) % (2 * np.pi) - np.pi
        curvature = np.abs(np.convolve(np.r_[turn[-4:], turn, turn[:4]], np.ones(9) / 9, "same")[4:-4] / g.seg_len)
        limit = np.minimum(self.config.max_speed, np.sqrt(self.config.lateral_accel / np.maximum(curvature, 1e-4)))
        # Backward pass (twice round the loop) so the car brakes before each corner.
        speed = limit.copy()
        for _ in range(2):
            for i in range(g.n - 1, -1, -1):
                ahead = speed[(i + 1) % g.n]
                speed[i] = min(speed[i], math.sqrt(ahead**2 + 2 * self.config.braking * g.seg_len[i]))
        self.speed_profile = speed
        self.curvature = curvature
        self._segment: int | None = None

    def reset(self) -> None:
        self._segment = None

    def __call__(self, x: float, y: float, yaw: float, speed: float) -> tuple[float, float]:
        """Steering (rad) and target speed (m/s) from the true pose."""
        g, c = self.geometry, self.config
        projection = g.project(x, y, self._segment)
        self._segment = projection.segment_index
        lookahead = max(c.min_lookahead_m, c.lookahead_s * max(speed, 0.0))
        tx, ty, _ = g.point_at(projection.s_m + lookahead)
        dx, dy = tx - x, ty - y
        local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy
        distance2 = dx * dx + dy * dy
        steer = math.atan(2 * WHEELBASE_M * local_y / max(distance2, 1e-6))
        target = float(self.speed_profile[projection.segment_index])
        return float(np.clip(steer, -c.max_steer, c.max_steer)), target

    def curvature_at(self, s_m: float) -> float:
        g = self.geometry
        index = int(np.searchsorted(g.cumulative_s, s_m % g.length_m, side="right") - 1)
        return float(self.curvature[index])
