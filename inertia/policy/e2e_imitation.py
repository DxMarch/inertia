"""Alternate camera-and-state imitation policy with the standard pit strategy."""

import math
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
from simulation.grand_prix.policy import Action, Observation

from inertia.driver import Driver as StrategyDriver
from inertia.policy.e2e_inputs import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    SKY_ROWS,
    SPEED_SCALE,
    STATE_SIZE,
    STEERING_SCALE,
    WEIGHTS_FILE,
    camera_input,
    state_input,
)


class Driver(StrategyDriver):
    def __init__(self) -> None:
        super().__init__()
        self.config["pit_early"] = 0.0
        self._infer: Any = None

    def load(self, weights_dir: Path | None) -> None:
        self.pit_compound = None
        if weights_dir is None:
            raise FileNotFoundError(f"weight directory containing {WEIGHTS_FILE} is required")
        checkpoint = weights_dir / WEIGHTS_FILE
        if checkpoint.resolve().parent != weights_dir.resolve() or not checkpoint.is_file():
            raise FileNotFoundError(f"missing staged checkpoint: {checkpoint}")

        torch = import_module("torch")
        torch.set_num_threads(1)
        model = torch.jit.load(str(checkpoint), map_location="cpu").eval()
        with torch.inference_mode():
            # Warm the scripted graph before actions are timed.
            frame = torch.zeros(1, 3, IMAGE_HEIGHT - SKY_ROWS, IMAGE_WIDTH, dtype=torch.uint8)
            state = torch.zeros(1, STATE_SIZE)
            model(frame, state)
            model(frame, state)

        @torch.inference_mode()
        def infer(frame: np.ndarray, state: np.ndarray) -> tuple[float, float]:
            steer, speed = model(torch.from_numpy(frame[None]), torch.from_numpy(state[None]))[0].tolist()
            return float(steer), float(speed)

        self._infer = infer

    def drive(self, observation: Observation) -> Action:
        if self._infer is None:
            raise RuntimeError("call load before driving the imitation policy")
        wear = observation.tyre_wear
        if wear is None and observation.car_state is not None:
            wear = observation.car_state.tyre_wear
        ahead = sum(car.valid and car.longitudinal_m > 0 for car in observation.opponents)
        state = state_input(np.asarray(observation.speed_mps), np.asarray(wear or 0.0), np.asarray(ahead))
        steer, speed = self._infer(camera_input(observation.frame), state)
        if not math.isfinite(steer) or not math.isfinite(speed):
            steer, speed = 0.0, 0.0
        request, compound = self._pit(observation)
        return Action(
            max(-STEERING_SCALE, min(STEERING_SCALE, steer * STEERING_SCALE)),
            max(0.0, min(SPEED_SCALE, speed * SPEED_SCALE)),
            request,
            compound,
        )


Drive = Driver
