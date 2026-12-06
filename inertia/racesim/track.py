"""Track model shared by the race loop, the opponents and the camera."""

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from simulation.grand_prix.race import TrackGeometry
from simulation.grand_prix.runoff import RunoffMap
from simulation.grand_prix.time_trial import TrackAssets

from inertia.racesim.circuits import circuit_name, load_circuit

PROFILE_STEP_M = 0.1


@dataclass
class RaceTrack:
    name: str
    assets: TrackAssets
    geometry: TrackGeometry

    @classmethod
    def load(cls, name: str) -> "RaceTrack":
        name = circuit_name(name)
        assets = load_circuit(name)
        return cls(name, assets, TrackGeometry(*assets.centerline_widths.T))

    @property
    def runoff(self) -> RunoffMap:
        return self.assets.runoff

    @property
    def length_m(self) -> float:
        return self.geometry.length_m

    @cached_property
    def curvature(self) -> np.ndarray:
        """Absolute centreline curvature (1/m) every PROFILE_STEP_M metres, smoothed over about 1.5 m."""
        g = self.geometry
        stations = np.arange(0.0, g.length_m, PROFILE_STEP_M)
        heading = np.unwrap([g.point_at(float(s))[2] for s in stations])
        heading = np.r_[heading, heading[0] + (heading[-1] - heading[0]) + (heading[1] - heading[0])]
        d_heading = np.diff(heading) / PROFILE_STEP_M
        d_heading -= np.round(d_heading * PROFILE_STEP_M / (2 * math.pi)) * 2 * math.pi / PROFILE_STEP_M
        window = max(1, int(1.5 / PROFILE_STEP_M))
        kernel = np.ones(window) / window
        padded = np.r_[d_heading[-window:], d_heading, d_heading[:window]]
        smooth = np.convolve(padded, kernel, mode="same")[window:-window]
        result: np.ndarray = np.abs(smooth)
        return result

    def speed_profile(self, max_speed: float, lateral_accel: float, braking: float) -> np.ndarray:
        """Fastest speed at every profile station that respects grip and the braking ahead (closed loop)."""
        v = np.minimum(max_speed, np.sqrt(lateral_accel / np.maximum(self.curvature, 1e-6)))
        n = len(v)
        for _ in range(2):  # two passes settle the wrap-around at the start line
            for i in range(n - 1, -1, -1):
                ahead = v[(i + 1) % n]
                v[i] = min(v[i], math.sqrt(ahead * ahead + 2 * braking * PROFILE_STEP_M))
        profile: np.ndarray = v
        return profile

    def profile_index(self, s_m: float) -> int:
        return int((s_m % self.length_m) / PROFILE_STEP_M) % len(self.curvature)
