"""Racing-line driving on circuits we have maps for, camera planner elsewhere.

The circuit comes from `race_info['track_length_m']` when the runner calls
`choose_starting_tyre`; otherwise we track the pose on every known map from the
start and keep the one whose road edges keep matching the camera. On unknown
circuits, or while the pose is lost, the camera-only `cv_planner` drives.
"""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from simulation.grand_prix.policy import Observation

from inertia.perception.cv_planner import Driver as Planner
from inertia.racing_line.follower import PoseTracker, RacingLineFollower
from inertia.racing_line.track import KNOWN_TRACKS, load_track, track_lengths

LENGTH_TOLERANCE = 0.03  # relative difference to accept a circuit by its length
IDENTIFY_TICKS = 400  # give up identifying after this many ticks (20 s)
# Grid slots sit behind the start line at a spacing we don't know: try these.
GRID_OFFSETS_M = (0.0, -2.0, -4.0, -7.0)


class _Hypothesis:
    """One guess of circuit and start position, tracked while the camera planner drives."""

    def __init__(self, name: str, start_s_m: float, phase: int, count: int) -> None:
        track = load_track(name)
        self.follower = RacingLineFollower(track, PoseTracker(track, track.wrap(start_s_m)))
        self.follower.pose.cov[0, 0] = 0.5**2
        # Stagger the slow re-acquisition search so hypotheses never all run it in one tick.
        self.follower.pose.reacquire_every = 4 * count
        self.follower.pose.ticks_since_reacquire = -4 * phase
        self.score = 1.0  # exponential average of match quality, 1 = perfect
        # With many hypotheses, each uses the camera on alternate ticks to bound the cost.
        self.camera_phase = phase % 2 if count > 4 else None

    def update(self, observation: Observation, steer: float) -> None:
        self.follower.last_steer = steer
        self.follower.use_camera = self.camera_phase is None or (observation.tick + self.camera_phase) % 2 == 0
        self.follower.observe(observation)
        self.follower.use_camera = True
        pose = self.follower.pose
        quality = min(pose.matched, 30) / 30 - 2 * min(pose.residual, 0.3) if pose.matched >= 6 else -0.6
        self.score += 0.05 * (quality - self.score)


class RacingLineDriver:
    def __init__(self) -> None:
        self.planner = Planner()
        self.follower: RacingLineFollower | None = None
        self.hypotheses: list[_Hypothesis] | None = None
        self.track_name: str | None = None
        self.last_steer = 0.0
        self.mode = "planner"

    def preload(self) -> None:
        """Compute every known racing line now, so the first ticks stay fast."""
        for name in KNOWN_TRACKS:
            load_track(name)

    def set_race_info(self, race_info: Mapping[str, Any]) -> None:
        length = race_info.get("track_length_m")
        names = match_length(float(length)) if length is not None else []
        if names:
            self.track_name = names[0]
            self._hypothesise([(name, offset) for name in names for offset in GRID_OFFSETS_M])

    def _hypothesise(self, guesses: list[tuple[str, float]]) -> None:
        self.hypotheses = [_Hypothesis(name, s0, i, len(guesses)) for i, (name, s0) in enumerate(guesses)]

    def _choose(self, hypothesis: _Hypothesis) -> None:
        hypothesis.follower.pose.reacquire_every = 4
        hypothesis.follower.pose.ticks_since_reacquire = 0
        self.track_name = hypothesis.follower.track.name
        self.follower = hypothesis.follower
        self.hypotheses = None

    def drive(self, observation: Observation) -> tuple[float, float]:
        speed = float(observation.speed_mps)
        if self.follower is None:
            self._identify(observation)
        planned = self.planner.drive(observation)
        if self.follower is not None:
            self.follower.last_steer = self.last_steer
            self.follower.observe(observation)
            if self.follower.healthy:
                steer, target = self.follower.control(speed)
                target = _traffic_limit(observation, _grip_limit(observation, target))
                self.mode = "line"
                self.last_steer = steer
                return steer, target
        self.mode = "planner"
        steer, target = planned.steering_rad, planned.target_speed_mps
        if target <= 0.0 and speed < 0.5:
            # The planner sees no road. Creep on, still turning the way we were, rather than park.
            steer, target = float(np.clip(1.5 * self.last_steer, -0.4, 0.4)), 0.8
        self.last_steer = steer
        return steer, target

    def _identify(self, observation: Observation) -> None:
        if self.hypotheses is None:
            if self.track_name is not None or observation.tick > 2:
                self.track_name = self.track_name or "unknown"  # unknown circuit, or we missed the start
                return
            self._hypothesise([(name, 0.0) for name in KNOWN_TRACKS])
        assert self.hypotheses is not None
        for hypothesis in self.hypotheses:
            hypothesis.update(observation, self.last_steer)
        ranked = sorted(self.hypotheses, key=lambda h: -h.score)
        best, second = ranked[0], ranked[1]
        same_track = best.follower.track is second.follower.track
        margin = 0.1 if same_track else 0.25
        if observation.tick >= 30 and best.score > 0.45 and best.score - second.score > margin:
            self._choose(best)
        elif same_track and observation.tick >= 200 and best.score > 0.45:
            self._choose(best)  # start offsets that agree are all good enough
        elif observation.tick >= IDENTIFY_TICKS:
            self.track_name = "unknown"
            self.hypotheses = None


def match_length(length_m: float) -> list[str]:
    """Known circuits within tolerance of a length (Spielberg and Zandvoort differ by 0.6%)."""
    lengths = track_lengths()
    return [name for name in KNOWN_TRACKS if abs(lengths[name] - length_m) <= LENGTH_TOLERANCE * lengths[name]]


def _grip_limit(observation: Observation, target: float) -> float:
    situation = observation.situation
    grip = getattr(situation, "grip_fraction", None) if situation is not None else None
    if grip is None or not math.isfinite(grip) or grip >= 1.0:
        return target
    return target * math.sqrt(max(grip, 0.3))


def _traffic_limit(observation: Observation, target: float) -> float:
    """Don't drive into a car close ahead on our line."""
    speed = float(observation.speed_mps)
    for car in observation.opponents:
        if not car.valid or not 0.0 < car.longitudinal_m < 2.0 or abs(car.lateral_m) > 0.45:
            continue
        their_speed = max(0.0, speed - car.closing_speed_mps)
        gap = car.longitudinal_m - car.length_m
        target = min(target, their_speed + max(0.0, gap - 0.4) * 1.5)
    return float(np.clip(target, 0.0, None))
