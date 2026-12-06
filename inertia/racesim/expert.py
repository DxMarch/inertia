"""Map-aware opponent driver: pure pursuit on an offset centreline with a grip-limited speed profile."""

import math
from dataclasses import dataclass, field

import numpy as np

from inertia.racesim.track import RaceTrack

WHEELBASE_M = 0.33
MAX_STEER_RAD = 0.4189


@dataclass
class Expert:
    track: RaceTrack
    max_speed: float = 5.0
    lateral_accel: float = 4.0
    braking: float = 5.0
    lateral_offset_m: float = 0.0
    profile: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.profile = self.track.speed_profile(self.max_speed, self.lateral_accel, self.braking)

    def control(self, x: float, y: float, yaw: float, speed: float, station: float) -> tuple[float, float]:
        g = self.track.geometry
        lookahead = max(0.6, 0.3 * speed + 0.4)
        tx, ty, _ = g.point_at(station + lookahead, self.lateral_offset_m)
        dx, dy = tx - x, ty - y
        alpha = (math.atan2(dy, dx) - yaw + math.pi) % (2 * math.pi) - math.pi
        steer = math.atan2(2 * WHEELBASE_M * math.sin(alpha), max(math.hypot(dx, dy), 1e-3))
        steer = min(max(steer, -MAX_STEER_RAD), MAX_STEER_RAD)
        return steer, float(self.profile[self.track.profile_index(station)])
