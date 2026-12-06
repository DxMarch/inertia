"""Use a first-lap curvature profile for speed planning, not steering."""

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from simulation.grand_prix.policy import Observation

from inertia.learned_driver import Driver as LearnedDriver
from inertia.learned_driver import SpeedParams

_CONTROL_PERIOD_S = 0.05
_SAMPLE_M = 0.5
_MATCH_INTERVAL_M = 1.0
_MATCH_WINDOW_M = 12.0
_TRUST_DISTANCE_M = 25.0
_SEARCH_OFFSETS_M = np.arange(-4.0, 4.5, 0.5)
_PREVIEW_M = np.arange(1.0, 11.0)
_BRAKING_MPS2 = 4.0
_MAX_STRAIGHT_MPS = 8.0


class LapProfile:
    def __init__(self, samples: list[tuple[float, float]], length_m: float) -> None:
        self.station, self.curvature = np.array(samples).T
        self.length_m = length_m

    def at(self, station: np.ndarray) -> np.ndarray:
        return np.asarray(np.interp(station, self.station, self.curvature, period=self.length_m))

    def match(self, recent: deque[tuple[float, float]], offset: float) -> float | None:
        station, live = np.array(recent).T
        if station[-1] - station[0] < _MATCH_WINDOW_M - _SAMPLE_M or np.std(live) < 0.04:
            return None
        candidates = offset + _SEARCH_OFFSETS_M
        predicted = self.at(station + candidates[:, None])
        errors = np.sqrt(np.mean((predicted - live) ** 2, axis=1))
        best = int(np.argmin(errors))
        alternatives = errors[np.abs(candidates - candidates[best]) >= 1.5]
        if best in (0, len(candidates) - 1) or errors[best] > 0.08 or alternatives.min() - errors[best] < 0.025:
            return None
        return float(candidates[best])


class Driver(LearnedDriver):
    def __init__(self, params: SpeedParams | None = None) -> None:
        params = params if params is not None else SpeedParams()
        super().__init__(params)
        self._straight_params = replace(params, max_speed_mps=max(params.max_speed_mps, _MAX_STRAIGHT_MPS))
        self._course_length_m: float | None = None
        self._reset_memory()

    def load(self, weights_dir: Path | None) -> None:
        super().load(weights_dir)
        self._course_length_m = None
        self._reset_memory()

    def choose_starting_tyre(self, race_info: Mapping[str, Any]) -> str:
        tyre = super().choose_starting_tyre(race_info)
        if "track_length_m" in race_info:
            self._course_length_m = self.track_length_m
        return tyre

    def _reset_memory(self) -> None:
        self._previous: Observation | None = None
        self._profile: LapProfile | None = None
        self._first_lap: list[tuple[float, float]] = []
        self._recording = False
        self._recent: deque[tuple[float, float]] = deque()
        self._distance = 0.0
        self._offset = 0.0
        self._trusted_at = -math.inf
        self._matched_at = -math.inf

    def _adjust_speed(
        self,
        observation: Observation,
        steer: float,
        curvature: float,
        grip: float,
        live_speed: float,
        *,
        recovering: bool,
    ) -> float:
        previous = self._previous
        if previous is None or observation.tick <= previous.tick or observation.phase != previous.phase:
            self._reset_memory()
            previous = None
        self._previous = observation
        situation = observation.situation
        if situation is None:
            self._recording = False
            self._recent.clear()
            self._trusted_at = -math.inf
            return live_speed

        prior = previous.situation if previous is not None else None
        lap_started = prior is not None and situation.lap == prior.lap + 1
        contiguous = previous is not None and observation.tick == previous.tick + 1
        if contiguous and previous is not None:
            self._distance += max(0.0, (previous.speed_mps + observation.speed_mps) / 2) * _CONTROL_PERIOD_S
        if lap_started:
            self._finish_recording(contiguous)
            self._distance = self._offset = 0.0
            self._trusted_at = 0.0
            self._matched_at = -math.inf
            self._recent.clear()
        elif prior is not None and prior.lap != situation.lap:
            contiguous = False

        car = observation.car_state
        prior_car = previous.car_state if previous is not None else None
        recovery = (
            car is not None
            and prior_car is not None
            and (
                car.track_limit_strikes > prior_car.track_limit_strikes
                or car.damage_fraction > prior_car.damage_fraction
            )
        )
        if (
            not math.isfinite(curvature)
            or observation.speed_mps < 0
            or recovery
            or situation.pit_requested
            or situation.pit_status not in ("not_required", "pending", "complete")
            or (previous is not None and (not contiguous or prior is None))
        ):
            self._recording = False
            self._recent.clear()
            self._trusted_at = -math.inf
            return live_speed

        if previous is None:
            self._recording = observation.tick == 0 and situation.lap == 1
        if self._recording and (not self._first_lap or self._distance - self._first_lap[-1][0] >= _SAMPLE_M):
            self._first_lap.append((self._distance, abs(curvature)))
        if self._profile is None:
            return live_speed
        if recovering:
            self._recent.clear()
            self._trusted_at = -math.inf
            return live_speed

        if not self._recent or self._distance - self._recent[-1][0] >= _SAMPLE_M:
            self._recent.append((self._distance, abs(curvature)))
        while self._distance - self._recent[0][0] > _MATCH_WINDOW_M + _SAMPLE_M:
            self._recent.popleft()
        if self._distance - self._matched_at >= _MATCH_INTERVAL_M:
            self._matched_at = self._distance
            offset = self._profile.match(self._recent, self._offset)
            if offset is not None:
                self._offset = offset
                self._trusted_at = self._distance
        if self._distance - self._trusted_at > _TRUST_DISTANCE_M:
            return live_speed

        preview = self._profile.at(self._distance + self._offset + _PREVIEW_M)
        straight_speed = self._straight_params.max_speed_mps
        corner_speed_sq = self.params.lateral_accel_mps2 * max(0.0, grip) / np.maximum(preview, 1e-4)
        braking_limit = math.sqrt(float(np.min(corner_speed_sq + 2 * _BRAKING_MPS2 * _PREVIEW_M)))
        straight = np.all(corner_speed_sq >= straight_speed**2)
        live_limit = (
            self._straight_params.target_speed(steer, curvature, grip, observation.speed_mps)
            if straight
            else live_speed
        )
        return min(live_limit, braking_limit)

    def _finish_recording(self, contiguous: bool) -> None:
        if self._recording and contiguous and self._distance >= 2 * _MATCH_WINDOW_M:
            course_length = self._course_length_m
            if course_length is None or abs(self._distance - course_length) <= 0.1 * course_length:
                self._profile = LapProfile(self._first_lap, self._distance)
        self._recording = False
        self._first_lap.clear()
