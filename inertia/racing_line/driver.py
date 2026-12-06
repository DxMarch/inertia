"""Learn both track edges on lap one, then follow a camera-validated racing line."""

import logging
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from simulation.grand_prix.policy import Action, Observation

from inertia.driver import Driver as Baseline
from inertia.learned_driver import Driver as Learned
from inertia.perception.learned import CHECKPOINT
from inertia.racing_line.edges import Corridor, measure
from inertia.racing_line.track import Track, build_track

_ROAD_STATUSES = ("not_required", "pending", "complete")
_CONTROL_PERIOD = 0.05
_WHEELBASE = 0.33
_ANCHOR = 2.25
_SEARCH = np.arange(-3.0, 3.01, 0.5)
_VALIDATE = np.array([1.25, 1.5, 1.75, 2.0, 2.25, 2.5])
_LOG = logging.getLogger(__name__)


class Driver(Baseline):
    def __init__(self) -> None:
        super().__init__()
        self.camera: Baseline = Baseline()
        self._expected_length: float | None = None
        self._reset_map()

    def _reset_map(self) -> None:
        self.track: Track | None = None
        self._samples: list[tuple[float, float, float]] = []
        self._odometry: list[tuple[float, float]] = []
        self._session: tuple[str, int, int] | None = None
        self._started_from_grid = False
        self._station = 0.0
        self._previous_speed = 0.0
        self._previous_steer = 0.0
        self._offset = 0.0
        self._blend = 0.0
        self.line_ticks = 0

    def load(self, weights_dir: Path | None) -> None:
        super().load(weights_dir)
        self.camera = Learned() if weights_dir is not None and (weights_dir / CHECKPOINT).is_file() else Baseline()
        self.camera.load(weights_dir)
        self._expected_length = None
        self._reset_map()

    def choose_starting_tyre(self, race_info: Mapping[str, Any]) -> str:
        self._reset_map()
        length = race_info.get("track_length_m")
        self._expected_length = float(length) if length is not None else None
        return self.camera.choose_starting_tyre(race_info)

    def drive(self, observation: Observation) -> Action:
        camera = self.camera.drive(observation)
        situation = observation.situation
        if situation is None or observation.phase not in ("race", "official", "practice"):
            return camera
        lap = situation.lap
        prior = self._session
        if prior is not None and (observation.phase != prior[0] or observation.tick <= prior[1] or lap < prior[2]):
            self._reset_map()
            prior = None
        if prior is None:
            self._started_from_grid = lap == 1 and observation.tick <= 3
        tick_delta = observation.tick - prior[1] if prior is not None else 0
        self._session = observation.phase, observation.tick, lap
        speed = max(0.0, observation.speed_mps)
        ds = (speed + self._previous_speed) * 0.5 * _CONTROL_PERIOD * tick_delta
        self._previous_speed = speed

        on_road = situation.pit_status in _ROAD_STATUSES
        if self._started_from_grid and lap == 1 and 0 < tick_delta <= 3 and on_road and ds > 0.01:
            self._odometry.append((self._station + 0.5 * ds, math.tan(self._previous_steer) / _WHEELBASE))
        self._previous_steer = camera.steering_rad
        road = (
            measure(observation.frame)
            if on_road
            and 0 < tick_delta <= 3
            and (lap == 1 or self.track is not None or (prior is not None and prior[2] == 1))
            else None
        )
        geometry = _geometry(road) if road is not None else None
        if geometry is not None:
            centre, angle, curvature, width = geometry
            lateral = _ANCHOR * math.sin(angle) - centre * math.cos(angle)
            ds *= float(np.clip(math.cos(angle) / max(0.55, 1.0 - lateral * curvature), 0.75, 1.25))
        self._station += ds

        if prior is not None and lap != prior[2]:
            if lap == 2 and prior[2] == 1:
                expected = self._expected_length
                _LOG.debug(
                    "Map capture: grid start=%s, distance=%.2f m, expected=%s m (tolerance 15%%)",
                    self._started_from_grid,
                    self._station,
                    expected,
                )
                if self._started_from_grid and (expected is None or abs(self._station - expected) < 0.15 * expected):
                    self.track = self._finish_map(expected)
                _LOG.debug("Map accepted: %s", self.track is not None)
                self._samples.clear()
                self._odometry.clear()
            self._station = self._offset = 0.0

        traffic = any(
            car.valid and -1.5 < car.longitudinal_m < 4.0 and abs(car.lateral_m) < 2.0 for car in observation.opponents
        )
        if self._started_from_grid and lap == 1 and geometry is not None:
            centre, angle, curvature, width = geometry
            station = self._station + _ANCHOR * math.cos(angle) + centre * math.sin(angle)
            if not self._samples or station > self._samples[-1][0] + 0.18:
                self._samples.append((station, curvature, width))

        target = None
        if (
            lap > 1
            and road is not None
            and geometry is not None
            and not traffic
            and not camera.pit_request
            and not situation.pit_requested
            and speed > 1.0
        ):
            centre, angle, curvature, _ = geometry
            target = self._follow(road, centre, angle, curvature, speed, situation.grip_fraction, camera)
        steer, speed_target = camera.steering_rad, camera.target_speed_mps
        if target is None:
            self._blend = 0.0
        else:
            self.line_ticks += 1
            steer, speed_target = target
        speed_target = min(speed_target, _traffic_cap(observation, steer, speed))
        return Action(steer, speed_target, camera.pit_request, camera.pit_compound)

    def _finish_map(self, expected: float | None) -> Track | None:
        distance = self._station
        # Anchor lap one to the timing line at its end; the grid is behind it.
        origin = max(0.0, distance - expected) if expected is not None else 0.0
        samples = [(s - origin, k, width) for s, k, width in self._samples if s >= origin]
        odometry = [(s - origin, k) for s, k in self._odometry if s >= origin]
        return build_track(distance - origin, samples, odometry)

    def _follow(
        self, road: Corridor, centre: float, angle: float, curvature: float, speed: float, grip: float, camera: Action
    ) -> tuple[float, float] | None:
        track = self.track
        if track is None or abs(math.atan(road.centre[1] + 2 * road.centre[2] * road.near)) > 0.50:
            return None
        anchor = self._station + _ANCHOR * math.cos(angle) + centre * math.sin(angle)
        candidates = anchor + self._offset + _SEARCH
        indices = track.indices(candidates)
        errors = np.abs(track.curvature[indices] - curvature)
        best = int(np.argmin(errors + np.abs(_SEARCH) * 0.014))
        if errors[best] > 0.13 or not track.observed[indices[best]]:
            return None
        self._offset = float(np.clip(self._offset + 0.12 * _SEARCH[best], -9.0, 9.0))
        index = indices[best]
        lead = 0.35 + 0.09 * speed
        lead_steps = max(1, round(lead / track.step))
        ahead = (index + np.arange(1, lead_steps + 1)) % len(track.line)
        if not np.all(track.observed[ahead]):
            return None
        target = ahead[-1]
        delta = track.line[target] - track.centre[index]
        forward = float(delta @ track.tangent[index])
        tangent = track.tangent[index]
        lateral = float(delta @ np.array([-tangent[1], tangent[0]]))
        x = _ANCHOR + math.cos(angle) * forward - math.sin(angle) * lateral
        y = centre + math.sin(angle) * forward + math.cos(angle) * lateral
        turn = 2 * y / (x * x + y * y)
        line_steer = math.atan(_WHEELBASE * turn)
        if abs(line_steer - camera.steering_rad) > 0.14:
            return None
        blend = min(1.0, self._blend + 0.10)
        steer = (1 - blend) * camera.steering_rad + blend * line_steer
        turn = math.tan(steer) / _WHEELBASE
        xs = _VALIDATE[(road.near <= _VALIDATE) & (road.far >= _VALIDATE)]
        right, left = road.bounds(xs)
        predicted = turn * xs**2 / (1 + np.sqrt(np.maximum(0, 1 - (turn * xs) ** 2)))
        if len(xs) < 3 or np.any((predicted < right + 0.25) | (predicted > left - 0.25)):
            return None
        self._blend = blend
        matched_station = self._station + candidates[best] - anchor
        profile_index = int(track.indices(np.asarray(matched_station + 0.5)))
        safe_grip = max(0.0, min(1.0, grip))
        plan = math.sqrt(safe_grip * min(track.speed_squared[profile_index], 4.2 / max(abs(turn), 1e-4)))
        return steer, min(camera.target_speed_mps, plan)


def _geometry(road: Corridor) -> tuple[float, float, float, float]:
    c0, c1, c2 = road.centre
    slope = c1 + 2 * c2 * _ANCHOR
    scale = math.hypot(1, slope)
    centre = c0 + c1 * _ANCHOR + c2 * _ANCHOR**2
    curvature = 2 * c2 / scale**3
    right, left = road.bounds(np.array(_ANCHOR))
    return float(centre), math.atan(slope), float(curvature), float((left - right) / scale)


def _traffic_cap(observation: Observation, steer: float, speed: float) -> float:
    cap = math.inf
    curvature = math.tan(steer) / _WHEELBASE
    for car in observation.opponents:
        forward = car.longitudinal_m
        if not car.valid or not 0.15 < forward < 12.0:
            continue
        lead = max(0.0, speed - max(car.closing_speed_mps, car.track_closing_speed_mps))
        half_corridor = max(car.width_m, 0.31) * (2.3 if lead < 1.0 else 1.8)
        # Compare to the swept path as well as the car's current heading.
        lateral = curvature * forward**2 / 2
        if min(abs(car.lateral_m), abs(car.lateral_m - lateral)) > half_corridor:
            continue
        free = max(0.0, forward - max(car.length_m, 0.58) - 0.40)
        cap = min(cap, free / 0.52, math.sqrt(lead**2 + 2 * 3.5 * free))
    return cap
