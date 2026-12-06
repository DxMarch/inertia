"""Race-time driver behind the official `driver:Drive` entry point.

The NumPy camera CNN in `inertia.policy.cnn` drives; it needs
`inertia.weights.npz` in the weights directory. Its steering is smoothed (EMA plus a
rate limit), its speed is scaled by `speed_gain` and by grip, then clamped to
`[lost_speed, speed_cap]`. An optional `driver_config.json` next to the weights
overrides those settings. A non-finite prediction holds the last steering at
`lost_speed` for that step.

The radar traffic layer (`inertia.strategy.traffic`) then caps the speed behind a car in
our path; its `traffic*` and `overtake*` keys can also be set in `driver_config.json`.
The rule-based tyre strategy chooses the starting compound and pit stops. Once a
stop is requested we keep requesting it until the mandatory stop is served.
"""

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simulation.grand_prix.policy import Action, Observation

from inertia.policy.cnn import LearnedPolicy
from inertia.strategy.traffic import DEFAULTS as TRAFFIC_DEFAULTS
from inertia.strategy.traffic import TrafficLayer
from inertia.strategy.tyre_strategy import choose_starting_tyre, recommend_pit_action

CONFIG_FILE = "driver_config.json"
MAX_STEER_RAD = 0.4
DEFAULT_CONFIG: dict[str, float] = {
    "speed_cap": 5.4,  # m/s; the training experts never exceed 5.4, the sim allows 8
    "lost_speed": 1.5,  # m/s floor, so the car never stops dead with an unchanging view
    "steer_ema": 0.5,  # weight of the new steering value in an EMA
    "steer_rate": 0.25,  # max steering change per step, rad
    "speed_gain": 1.0,  # multiplier on the predicted speed, before grip scaling and the cap
    **TRAFFIC_DEFAULTS,
}


class Driver:
    def __init__(self) -> None:
        self.config = dict(DEFAULT_CONFIG)
        self.policy: LearnedPolicy | None = None
        self.traffic = TrafficLayer(self.config)
        self.last_steer = 0.0
        self.track_length_m = 400.0
        self.pit_compound: str | None = None

    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise FileNotFoundError("the driver needs a weights directory with its checkpoint")
        weights_dir = Path(weights_dir)
        self.config = dict(DEFAULT_CONFIG)
        if (weights_dir / CONFIG_FILE).is_file():
            overrides = json.loads((weights_dir / CONFIG_FILE).read_text())
            # Older configs select the policy; only the CNN exists now.
            policy = overrides.pop("policy", "learned")
            if policy != "learned":
                raise ValueError(f"policy {policy!r} was removed; only 'learned' is supported")
            unknown = set(overrides) - set(DEFAULT_CONFIG)
            if unknown:
                raise ValueError(f"unknown {CONFIG_FILE} keys: {sorted(unknown)}")
            self.config.update({key: float(value) for key, value in overrides.items()})
        self.policy = LearnedPolicy(weights_dir)  # warms itself up
        self.traffic = TrafficLayer(self.config)
        self.last_steer = 0.0
        self.pit_compound = None

    def choose_starting_tyre(self, race_info: Mapping[str, Any]) -> str:
        self.track_length_m = float(race_info.get("track_length_m", 400.0))
        return choose_starting_tyre(race_info)

    def drive(self, observation: Observation) -> Action:
        steer, speed = self._controls(observation)
        # Traffic last: it may slow below lost_speed (down to traffic_min_speed) to avoid a car.
        steer, speed = self.traffic.apply(steer, speed, observation)
        steer = min(max(steer, -MAX_STEER_RAD), MAX_STEER_RAD)
        pit_request, pit_compound = self._pit(observation)
        return Action(steer, speed, pit_request, pit_compound)

    def _controls(self, observation: Observation) -> tuple[float, float]:
        if self.policy is None:
            raise RuntimeError("load() must be called before drive()")
        cfg = self.config
        steer, speed = self.policy.predict(observation.frame, observation.speed_mps)
        if not (math.isfinite(steer) and math.isfinite(speed)):
            return self.last_steer, cfg["lost_speed"]
        steer = cfg["steer_ema"] * steer + (1 - cfg["steer_ema"]) * self.last_steer
        steer = min(max(steer, self.last_steer - cfg["steer_rate"]), self.last_steer + cfg["steer_rate"])
        steer = min(max(steer, -MAX_STEER_RAD), MAX_STEER_RAD)
        self.last_steer = steer
        speed *= cfg["speed_gain"]
        grip = getattr(observation.situation, "grip_fraction", None)
        if grip is not None:
            speed *= math.sqrt(min(1.0, max(0.4, grip)))
        speed = min(max(speed, cfg["lost_speed"]), cfg["speed_cap"])
        return float(steer), float(speed)

    def _pit(self, observation: Observation) -> tuple[bool, str | None]:
        situation = observation.situation
        if situation is None:
            return False, None
        if situation.mandatory_stop_served:
            self.pit_compound = None
            return recommend_pit_action(observation, track_length_m=self.track_length_m)
        if self.pit_compound is None:
            request, compound = recommend_pit_action(observation, track_length_m=self.track_length_m)
            if request and compound is not None:
                self.pit_compound = compound
        if self.pit_compound is not None:
            return True, self.pit_compound
        return False, None
