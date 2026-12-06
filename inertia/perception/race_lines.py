"""Camera-only line following with radar-based following distance."""

import math
from pathlib import Path

import numpy as np
import torch
from simulation.grand_prix.policy import Action, Observation
from torch import Tensor

from inertia.driver import Driver as RaceDriver
from inertia.perception.cv_planner import _DISTANCES, _LATERAL, _centerline, _ground_pixels
from inertia.perception.garage_policy import ActorCritic, camera_features, traffic_features

_LINE_ROWS = int(np.searchsorted(_DISTANCES, 6, side="right"))
_LINE_DISTANCES = _DISTANCES[:_LINE_ROWS]
_LINE_INDICES = np.arange(_LINE_ROWS)


def road_centres(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, columns, visible = _ground_pixels(*frame.shape[:2])
    visible = visible[:_LINE_ROWS]
    red, green, blue = frame[rows[:_LINE_ROWS, None], columns[:_LINE_ROWS]].transpose(2, 0, 1)
    light = np.minimum(np.minimum(red, green), blue)
    near_white = np.maximum(np.maximum(red, green), blue) - light < 45
    ordered = np.sort(np.where(visible, light, 255), axis=1)
    rank = np.maximum(0, visible.sum(axis=1) - 1) * 0.25
    lower = rank.astype(int)
    upper = np.ceil(rank).astype(int)
    lo, hi = ordered[_LINE_INDICES, lower], ordered[_LINE_INDICES, upper]
    quartiles = lo + (hi - lo) * (rank - lower)
    markings = (light >= np.maximum(105, quartiles + 23)[:, None]) & near_white & visible
    centers, distances = [], []
    expected, width = 0.0, 1.96
    for distance, bright in zip(_LINE_DISTANCES, markings, strict=True):
        changes = np.flatnonzero(np.diff(bright, prepend=False, append=False))
        edges = (_LATERAL[changes[::2]] + _LATERAL[changes[1::2] - 1]) / 2
        sizes = changes[1::2] - changes[::2]
        edges = edges[sizes < 24]
        if len(edges) == 0:
            continue
        a, b = np.triu_indices(len(edges), 1)
        span = edges[b] - edges[a]
        middle = (edges[a] + edges[b]) / 2
        valid = (span > 1.1) & (span < 3.2) & (abs(middle - expected) < 1.1)
        if np.any(valid):
            cost = abs(span - width) + 2 * abs(middle - expected)
            best = int(np.argmin(np.where(valid, cost, np.inf)))
            center = float(middle[best])
            width = 0.82 * width + 0.18 * float(span[best])
        else:
            candidates = np.r_[edges + width / 2, edges - width / 2]
            center = float(candidates[np.argmin(abs(candidates - expected))])
            if abs(center - expected) > 0.65:
                continue
        centers.append(center)
        distances.append(distance)
        expected = center
    return np.asarray(distances), np.asarray(centers)


def traffic_cap(observation: Observation, steering: float, headway: float) -> float:
    cap = 8.0
    curvature = math.tan(steering) / 0.33
    for car in observation.opponents:
        lon = car.longitudinal_m
        if not car.valid or not 0 < lon < 12 or car.track_gap_m <= 0:
            continue
        path = float(np.clip(0.5 * curvature * lon**2, -3, 3))
        if min(abs(car.lateral_m - path), abs(car.lateral_m)) > 0.62 + 0.04 * lon:
            continue
        pace = max(0.0, observation.speed_mps - car.track_closing_speed_mps)
        room = car.track_gap_m - 0.58 - 0.32 - headway * observation.speed_mps
        target = math.sqrt(max(0.0, pace**2 + 5.4 * room))
        cap = min(cap, target)
    return cap


def plan(observation: Observation) -> Action:
    frame = observation.frame
    if frame.shape == (240, 320, 3):
        pixels = frame[::2, ::2].astype(np.uint16) + frame[1::2, ::2]
        pixels += frame[::2, 1::2]
        pixels += frame[1::2, 1::2]
        frame = (pixels // 4).astype(np.uint8)
    distances, centers = road_centres(frame)
    if len(distances) < 3:
        distances, centers = _centerline(frame)
    if not len(distances):
        return Action(0.0, 0.65)
    speed = observation.speed_mps
    aim = float(np.clip(1.1 + 0.22 * speed, distances[0], distances[-1]))
    lateral = float(np.interp(aim, distances, centers))
    curvature = 2 * lateral / (aim**2 + lateral**2)
    steer = float(np.clip(math.atan(0.33 * curvature), -0.4, 0.4))
    grip = observation.situation.grip_fraction if observation.situation is not None else 1.0
    target = min(5.2, math.sqrt(3.5 * max(0.35, grip) / max(abs(curvature), 0.001)))
    target = min(target, 1.7 + 0.9 * float(distances[-1]), traffic_cap(observation, steer, 0.32))
    return Action(steer, target)


def residual_action(observation: Observation, latent: Tensor, pit: tuple[bool, str | None]) -> Action:
    teacher = plan(observation)
    steer_delta, speed_delta = latent.tanh().tolist()
    steer = min(0.4, max(-0.4, teacher.steering_rad + 0.025 * steer_delta))
    speed = max(0.0, teacher.target_speed_mps + 0.55 * speed_delta)
    speed = min(speed, traffic_cap(observation, steer, 0.32))
    return Action(steer, speed, *pit)


class Driver(RaceDriver):
    def load(self, weights_dir: Path | None) -> None:
        super().load(weights_dir)
        if weights_dir is None:
            raise ValueError("residual PPO weights are required")
        torch.set_num_threads(1)
        self.model = ActorCritic()
        self.model.load_state_dict(torch.load(weights_dir / "actor.pt", map_location="cpu", weights_only=True))
        self.model.eval()

    @torch.inference_mode()
    def drive(self, observation: Observation) -> Action:
        image = torch.from_numpy(camera_features(observation.frame))[None]
        traffic = torch.from_numpy(traffic_features(observation))[None]
        mean, _ = self.model(image, torch.tensor([observation.speed_mps]), traffic)
        return residual_action(observation, mean[0], self._pit(observation))
