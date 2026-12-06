"""Alternative race policy: learned steering and curvature, formula-based speed."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simulation.grand_prix.policy import Action, Observation

from inertia.driver import Driver as BaselineDriver
from inertia.perception.cv_planner import _centerline
from inertia.perception.learned import Perception

_WHEELBASE_M = 0.33
_RECOVERY_START_M = 0.30
_RECOVERY_FULL_M = 0.55
_RECOVERY_LOOKAHEAD_M = 1.75
_RECOVERY_SPEED_MPS = 5.5


def _edge_recovery(frame: np.ndarray, steer: float, max_speed: float) -> tuple[float, float]:
    distances, centers = _centerline(frame, max_distance=_RECOVERY_LOOKAHEAD_M)
    if len(distances) < 3 or abs(centers[0]) <= _RECOVERY_START_M:
        return steer, max_speed

    forward = min(_RECOVERY_LOOKAHEAD_M, distances[-1])
    lateral = float(np.interp(forward, distances, centers))
    correction = float(np.clip(math.atan(2 * _WHEELBASE_M * lateral / (forward**2 + lateral**2)), -0.4, 0.4))
    if lateral * centers[0] <= 0 or (correction - steer) * lateral <= 0:
        return steer, max_speed

    blend = min(1.0, (abs(centers[0]) - _RECOVERY_START_M) / (_RECOVERY_FULL_M - _RECOVERY_START_M))
    cap = (1 - blend) * max_speed + blend * _RECOVERY_SPEED_MPS
    return (1 - blend) * steer + blend * correction, cap


@dataclass(frozen=True)
class SpeedParams:
    max_speed_mps: float = 7.125700948869508
    lateral_accel_mps2: float = 6.0
    steering_weight: float = 1.4042649204563618
    brake_gain: float = 0.44438558670507844

    def target_speed(self, steer: float, curvature: float, grip: float, speed: float) -> float:
        turning = abs(math.tan(steer)) / _WHEELBASE_M
        effective_curvature = max(abs(curvature), self.steering_weight * turning, 1e-4)
        corner_limit = math.sqrt(self.lateral_accel_mps2 * max(0.0, grip) / effective_curvature)
        target = min(self.max_speed_mps, corner_limit)
        return max(0.0, target - self.brake_gain * max(0.0, speed - target))


class Driver(BaselineDriver):
    def __init__(self, params: SpeedParams = SpeedParams()) -> None:
        super().__init__()
        self.params = params
        self.perception: Perception | None = None

    def load(self, weights_dir: Path | None) -> None:
        super().load(weights_dir)
        if weights_dir is None:
            raise ValueError("The learned driver requires a staged weights directory")
        self.perception = Perception(weights_dir)

    def drive(self, observation: Observation) -> Action:
        if self.perception is None:
            raise RuntimeError("Call load(weights_dir) before driving")
        steer, curvature = self.perception.predict(observation.frame)
        recovering = False
        if math.isfinite(steer) and math.isfinite(curvature):
            steer = min(0.4, max(-0.4, steer))
            grip = observation.situation.grip_fraction if observation.situation is not None else 1.0
            recovered_steer, recovery_cap = _edge_recovery(observation.frame, steer, self.params.max_speed_mps)
            recovering = (recovered_steer, recovery_cap) != (steer, self.params.max_speed_mps)
            steer = recovered_steer
            speed = min(recovery_cap, self.params.target_speed(steer, curvature, grip, observation.speed_mps))
        else:
            steer, curvature, grip, speed = 0.0, math.nan, 0.0, 0.0
        speed = self._adjust_speed(observation, steer, curvature, grip, speed, recovering=recovering)
        pit_request, pit_compound = self._pit(observation)
        return Action(steer, speed, pit_request, pit_compound)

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
        return live_speed
