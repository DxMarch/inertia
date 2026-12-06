"""Race-time driver behind the official `driver:Drive` entry point.

The NumPy camera CNN in `inertia.policy.cnn` drives; it needs
`inertia.weights.npz` in the weights directory. Its steering is smoothed (EMA plus a
rate limit), its speed is scaled by `speed_gain` and by grip, then clamped to
`[lost_speed, speed_cap]`. An optional `driver_config.json` next to the weights
overrides those settings. A non-finite prediction holds the last steering at
`lost_speed` for that step.

The radar traffic layer (`inertia.strategy.traffic`) then caps the speed behind a car in
our path; its `traffic*` and `overtake*` keys can also be set in `driver_config.json`.
The rule-based tyre strategy chooses the starting compound and pit stops. With
`pit_early` (default) we request the mandatory stop as soon as the pit window opens,
on a compound we haven't used; otherwise `recommend_pit_action` picks the lap. Once a
stop is requested we keep requesting it until the mandatory stop is served.

With `practice_probe` (default), the first two actions of a practice run encode facts
about the camera frame instead of driving (see `_probe`), so portal telemetry shows what
the server renders.
"""

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from simulation.grand_prix.policy import Action, Observation

from inertia.policy.cnn import LearnedPolicy
from inertia.strategy.traffic import DEFAULTS as TRAFFIC_DEFAULTS
from inertia.strategy.traffic import TrafficLayer
from inertia.strategy.tyre_strategy import (
    COMPOUNDS,
    choose_pit_compound,
    choose_starting_tyre,
    recommend_pit_action,
)

CONFIG_FILE = "driver_config.json"
MAX_STEER_RAD = 0.4
DEFAULT_CONFIG: dict[str, float] = {
    "speed_cap": 5.4,  # m/s; the training experts never exceed 5.4, the sim allows 8
    "lost_speed": 1.5,  # m/s floor, so the car never stops dead with an unchanging view
    "steer_ema": 0.5,  # weight of the new steering value in an EMA
    "steer_rate": 0.25,  # max steering change per step, rad
    "speed_gain": 1.0,  # multiplier on the predicted speed, before grip scaling and the cap
    # Adaptive speed gain (off by default): start at `speed_gain`, raise by `gain_step` after each
    # `gain_raise_m` metres (default: one lap) without a new strike, up to `gain_max`; each new strike
    # drops it by `gain_drop` (not below `gain_floor`) and restarts the clean distance; at
    # `gain_freeze_strikes` strikes it never rises again.
    "adaptive_gain": 0.0,
    "gain_max": 1.15,
    "gain_step": 0.02,
    "gain_drop": 0.1,
    "gain_floor": 0.8,
    "gain_freeze_strikes": 2.0,
    "gain_raise_m": 0.0,  # 0: one lap (track_length_m)
    "pit_early": 1.0,  # 1: serve the mandatory stop as soon as the pit window opens
    "practice_probe": 1.0,  # 1: encode camera-frame facts in the first two practice actions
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
        self.calls = 0
        self._reset_gain()

    def _reset_gain(self) -> None:
        self.gain = self.config["speed_gain"]
        self._strikes = 0
        self._clean_m = 0.0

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
        self.calls = 0
        self._reset_gain()

    def _adapt_gain(self, observation: Observation) -> float:
        """Live speed gain: creep up while strike-free, back off on every new track-limit strike."""
        cfg = self.config
        base = cfg["speed_gain"]
        if not cfg["adaptive_gain"]:
            return base
        try:
            strikes = int(getattr(observation.car_state, "track_limit_strikes", self._strikes) or 0)
            self._clean_m += max(0.0, float(observation.speed_mps)) * 0.05
        except (TypeError, ValueError):
            return self.gain  # unreadable fields: keep the current gain
        if strikes > self._strikes:
            self.gain = max(cfg["gain_floor"], self.gain - cfg["gain_drop"] * (strikes - self._strikes))
            self._clean_m = 0.0
        self._strikes = strikes
        step_m = cfg["gain_raise_m"] or self.track_length_m
        if self._clean_m >= step_m:
            self._clean_m = 0.0
            if strikes < cfg["gain_freeze_strikes"]:
                self.gain = min(cfg["gain_max"], self.gain + cfg["gain_step"])
        return self.gain

    def choose_starting_tyre(self, race_info: Mapping[str, Any]) -> str:
        self.track_length_m = float(race_info.get("track_length_m", 400.0))
        return choose_starting_tyre(race_info)

    def drive(self, observation: Observation) -> Action:
        self.calls += 1
        if self.config["practice_probe"] and self.calls <= 2 and observation.phase == "practice":
            return self._probe(observation, self.calls)
        steer, speed = self._controls(observation)
        # Traffic last: it may slow below lost_speed (down to traffic_min_speed) to avoid a car.
        steer, speed = self.traffic.apply(steer, speed, observation)
        steer = min(max(steer, -MAX_STEER_RAD), MAX_STEER_RAD)
        pit_request, pit_compound = self._pit(observation)
        return Action(steer, speed, pit_request, pit_compound)

    @staticmethod
    def _probe(observation: Observation, call: int) -> Action:
        """Encode frame facts into the logged action (practice only, first two calls, ~0.1 s).

        call 1: target_speed = 2 + height/1000 + width/1e6; steering = mean pixel value / 1e4
        call 2: target_speed = 2 + fraction of red pixels (R > G+40 and R > B+40; the public
                sim's kerbs are red); steering = fraction of green pixels (G > R+20 and G > B+20) / 100
        """
        frame = np.asarray(observation.frame)
        height, width = frame.shape[:2]
        if call == 1:
            return Action(float(frame.mean()) / 1e4, 2.0 + height / 1000 + width / 1e6)
        r, g, b = (frame[..., i].astype(np.int16) for i in range(3))
        red = float(((r > g + 40) & (r > b + 40)).mean())
        green = float(((g > r + 20) & (g > b + 20)).mean())
        return Action(green / 100, 2.0 + red)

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
        speed *= self._adapt_gain(observation)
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
        if self.pit_compound is None and self.config["pit_early"] and situation.pit_window_open:
            self.pit_compound = self._fresh_compound(situation)
        if self.pit_compound is None:
            request, compound = recommend_pit_action(observation, track_length_m=self.track_length_m)
            if request and compound is not None:
                self.pit_compound = compound
        if self.pit_compound is not None:
            return True, self.pit_compound
        return False, None

    def _fresh_compound(self, situation: Any) -> str:
        """Best compound for the rest of the race among those we haven't used yet."""
        current = str(getattr(situation, "tyre_compound", None) or "medium")
        used = tuple({current, *(getattr(situation, "compounds_used", None) or ())})
        compound = choose_pit_compound(
            current_compound=current,
            compounds_used=used,
            remaining_laps=max(1, int(situation.total_laps) - int(situation.lap)),
            track_degradation=float(getattr(situation, "track_degradation", None) or 1.0),
            total_laps=int(situation.total_laps),
            track_length_m=self.track_length_m,
        )
        if compound == current:  # can't happen with three compounds; stay safe anyway
            compound = next(c for c in COMPOUNDS if c != current)
        return compound
