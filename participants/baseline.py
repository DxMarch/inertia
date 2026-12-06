"""Camera-only baseline: road-geometry planner, speed cap and a mandatory pit stop."""

import json
import math

import numpy as np

from simulation.grand_prix.policy import Action, Observation

from . import cv_planner

DEFAULTS = {"speed_cap": 5.4, "lost_speed": 1.5}


class Driver:
    def __init__(self):
        self.config = dict(DEFAULTS)
        self.planner = cv_planner.Driver()
        self.last_steer = 0.0

    def load(self, weights_dir):
        if weights_dir is not None and (weights_dir / "driver_config.json").is_file():
            self.config.update(json.loads((weights_dir / "driver_config.json").read_text()))
        # Warm the projection cache before the first timed action.
        cv_planner._centerline(np.zeros((240, 320, 3), dtype=np.uint8))

    def choose_starting_tyre(self, race_info):
        return "medium"

    def drive(self, observation: Observation) -> Action:
        distances, _ = cv_planner._centerline(observation.frame)
        if len(distances):
            action = self.planner.drive(observation)
            steer, speed = action.steering_rad, action.target_speed_mps
            self.last_steer = steer
        else:
            # Never stop dead: the view would not change and the car would stay stuck.
            steer, speed = self.last_steer, self.config["lost_speed"]

        situation = observation.situation
        grip = getattr(situation, "grip_fraction", None)
        if grip is not None:
            speed *= math.sqrt(min(1.0, max(0.4, grip)))
        speed = float(min(max(speed, self.config["lost_speed"]), self.config["speed_cap"]))

        pit, compound = self._pit(situation)
        return Action(float(steer), speed, pit, compound)

    @staticmethod
    def _pit(situation):
        """Stop at the first opportunity and keep asking until the stop is served."""
        if (situation is None or not getattr(situation, "pit_window_open", False)
                or getattr(situation, "mandatory_stop_served", False)):
            return False, None
        used = set(getattr(situation, "compounds_used", ()) or ())
        used.add(getattr(situation, "tyre_compound", "medium"))
        compound = next((c for c in ("hard", "medium", "soft") if c not in used), "hard")
        return True, compound
