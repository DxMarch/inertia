"""Registration and built-in imitation baselines for the model factory."""

import importlib
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from simulation.grand_prix.policy import Action, Observation

from inertia.training.dataset import Shard
from inertia.training.model_registry import path_component


class Driver(Protocol):
    def load(self, weights_dir: Path | None) -> None: ...

    def drive(self, observation: Observation) -> Action: ...


class Trainer(Protocol):
    def __call__(self, shards: tuple[Shard, ...], weights_dir: Path, *, seed: int) -> None: ...


@dataclass(frozen=True)
class PolicySpec:
    name: str
    driver: Callable[[], Driver]
    train: Trainer

    def __post_init__(self) -> None:
        path_component(self.name)


class MeanDriver:
    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError("weights are required")
        self.action = Action(*json.loads((weights_dir / "mean.json").read_text()))

    def drive(self, observation: Observation) -> Action:
        return self.action


def train_mean(shards: tuple[Shard, ...], weights_dir: Path, *, seed: int) -> None:
    total = np.zeros(2)
    count = 0
    for shard in shards:
        with np.load(shard.path, allow_pickle=False) as data:
            actions = data["actions"]
        total += actions.sum(axis=0, dtype=np.float64)
        count += len(actions)
    if not count:
        raise ValueError("no training frames")
    (weights_dir / "mean.json").write_text(json.dumps((total / count).tolist(), allow_nan=False))


class SpeedLinearDriver:
    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError("weights are required")
        self.coefficients = np.asarray(json.loads((weights_dir / "speed-linear.json").read_text()))

    def drive(self, observation: Observation) -> Action:
        steering, speed = np.array([1, observation.speed_mps]) @ self.coefficients
        return Action(float(np.clip(steering, -0.4, 0.4)), max(0.0, float(speed)))


def train_speed_linear(shards: tuple[Shard, ...], weights_dir: Path, *, seed: int) -> None:
    gram = np.zeros((2, 2))
    cross = np.zeros((2, 2))
    for shard in shards:
        with np.load(shard.path, allow_pickle=False) as data:
            speeds, actions = data["speeds"], data["actions"]
        features = np.column_stack((np.ones(len(speeds)), speeds))
        gram += features.T @ features
        cross += features.T @ actions
    if not gram[0, 0]:
        raise ValueError("no training frames")
    coefficients = np.linalg.pinv(gram) @ cross
    (weights_dir / "speed-linear.json").write_text(json.dumps(coefficients.tolist(), allow_nan=False))


def registry(modules: Iterable[str] = ()) -> dict[str, PolicySpec]:
    specs = {
        "mean": PolicySpec("mean", MeanDriver, train_mean),
        "speed-linear": PolicySpec("speed-linear", SpeedLinearDriver, train_speed_linear),
    }
    for module in modules:
        for spec in importlib.import_module(module).POLICIES:
            if not isinstance(spec, PolicySpec):
                raise TypeError(f"{module}.POLICIES must contain PolicySpec entries")
            if spec.name in specs:
                raise ValueError(f"duplicate policy: {spec.name}")
            specs[spec.name] = spec
    return specs
