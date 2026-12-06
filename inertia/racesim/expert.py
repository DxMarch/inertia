"""Map-aware opponent driver: pure pursuit on an offset centreline with a grip-limited speed profile.

Noise makes the field less perfect: steering jitter, a wandering racing line, lap-to-lap pace
changes and occasional mistakes (a lock-up that scrubs speed, or running wide).
"""

import math
from dataclasses import dataclass, field

import numpy as np

from inertia.racesim.track import RaceTrack

WHEELBASE_M = 0.33
MAX_STEER_RAD = 0.4189
CONTROL_DT = 0.05


@dataclass
class Noise:
    steer_rad: float = 0.02  # std of an autocorrelated steering jitter
    line_m: float = 0.2  # std of a slowly wandering lateral offset
    pace: float = 0.03  # std of the per-lap pace factor
    mistakes_per_lap: float = 0.3
    mistake_s: float = 1.2

    @classmethod
    def off(cls) -> "Noise":
        return cls(0.0, 0.0, 0.0, 0.0)


@dataclass
class Expert:
    track: RaceTrack
    max_speed: float = 5.0
    lateral_accel: float = 4.0
    braking: float = 5.0
    lateral_offset_m: float = 0.0
    noise: Noise = field(default_factory=Noise)
    seed: int = 0
    profile: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.profile = self.track.speed_profile(self.max_speed, self.lateral_accel, self.braking)
        self.rng = np.random.default_rng(self.seed)
        self.steer_jitter = 0.0
        self.line = 0.0
        self.pace = 1.0
        self.lap = -1
        self.mistake_left_s = 0.0
        self.mistake_kind = ""

    def _update_noise(self, lap: int) -> None:
        n, rng = self.noise, self.rng
        keep = math.exp(-CONTROL_DT / 0.5)
        self.steer_jitter = keep * self.steer_jitter + math.sqrt(1 - keep * keep) * n.steer_rad * rng.normal()
        keep_line = math.exp(-CONTROL_DT / 4.0)
        self.line = keep_line * self.line + math.sqrt(1 - keep_line * keep_line) * n.line_m * rng.normal()
        if lap != self.lap:
            self.lap = lap
            self.pace = float(np.clip(1 + n.pace * rng.normal(), 0.85, 1.08))
        if self.mistake_left_s > 0:
            self.mistake_left_s -= CONTROL_DT
        elif rng.random() < n.mistakes_per_lap * CONTROL_DT * self.max_speed / self.track.length_m:
            self.mistake_left_s = n.mistake_s
            self.mistake_kind = "lockup" if rng.random() < 0.5 else "wide"

    def control(
        self, x: float, y: float, yaw: float, speed: float, station: float, lap: int = 0
    ) -> tuple[float, float]:
        self._update_noise(lap)
        g = self.track.geometry
        offset = self.lateral_offset_m + self.line
        target_speed = float(self.profile[self.track.profile_index(station)]) * self.pace
        if self.mistake_left_s > 0 and self.mistake_kind == "wide":
            turn = (g.point_at(station + 2.0)[2] - g.point_at(station)[2] + math.pi) % (2 * math.pi) - math.pi
            offset -= math.copysign(0.6, turn)  # drift to the outside of the corner
        elif self.mistake_left_s > 0:
            target_speed *= 0.5
        half = float(min(g.width_at(station))) - 0.2
        offset = min(max(offset, -half), half)
        lookahead = max(0.6, 0.3 * speed + 0.4)
        tx, ty, _ = g.point_at(station + lookahead, offset)
        dx, dy = tx - x, ty - y
        alpha = (math.atan2(dy, dx) - yaw + math.pi) % (2 * math.pi) - math.pi
        steer = math.atan2(2 * WHEELBASE_M * math.sin(alpha), max(math.hypot(dx, dy), 1e-3)) + self.steer_jitter
        steer = min(max(steer, -MAX_STEER_RAD), MAX_STEER_RAD)
        return steer, target_speed
