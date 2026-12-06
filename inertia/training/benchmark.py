"""Benchmark driver artifacts with a replaceable evaluation backend."""

import csv
import math
from collections.abc import Callable, Collection
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Protocol

from simulation.grand_prix.policy import Action

from inertia.training.dataset import Shard, replay
from inertia.training.model_registry import ModelRegistry
from inertia.training.policies import Driver, PolicySpec


@dataclass(frozen=True)
class Evaluation:
    score: float
    metrics: dict[str, float | int]


class Evaluator(Protocol):
    def __call__(self, make_driver: Callable[[], Driver], /) -> Evaluation: ...


@dataclass(frozen=True)
class ReplayEvaluator:
    shards: tuple[Shard, ...]

    def __call__(self, make_driver: Callable[[], Driver], /) -> Evaluation:
        count = 0
        steer_abs = steer_sq = speed_abs = speed_sq = 0.0
        for shard in self.shards:
            for observation, teacher, first in replay(shard):
                if first:
                    driver = make_driver()
                action = driver.drive(observation)
                if not isinstance(action, Action):
                    raise TypeError("drive() must return a Grand Prix Action")
                steer = action.steering_rad - teacher.steering_rad
                speed = action.target_speed_mps - teacher.target_speed_mps
                steer_abs += abs(steer)
                steer_sq += steer**2
                speed_abs += abs(speed)
                speed_sq += speed**2
                count += 1
        if not count:
            raise ValueError("no held-out frames")
        steer_mae, speed_mae = steer_abs / count, speed_abs / count
        return Evaluation(
            score=(steer_mae / 0.8 + speed_mae / 8.0) / 2,
            metrics={
                "frames": count,
                "steering_mae_rad": steer_mae,
                "target_speed_mae_mps": speed_mae,
                "steering_rmse_rad": math.sqrt(steer_sq / count),
                "target_speed_rmse_mps": math.sqrt(speed_sq / count),
            },
        )


def evaluate(spec: PolicySpec, weights: Path, evaluator: Evaluator) -> Evaluation:
    def make_driver() -> Driver:
        driver = spec.driver()
        driver.load(weights)
        return driver

    return evaluator(make_driver)


@dataclass(frozen=True)
class Result:
    policy: str
    version: str
    evaluation: Evaluation


def rank_models(
    specs: dict[str, PolicySpec],
    models: ModelRegistry,
    evaluator: Evaluator,
    *,
    policies: Collection[str] | None = None,
) -> tuple[list[Result], list[str]]:
    selected = specs.keys() if policies is None else set(policies)
    if unknown := selected - specs.keys():
        raise ValueError(f"unregistered policies: {', '.join(sorted(unknown))}; include their --plugin modules")
    ranked = []
    found = set()
    for record in models.list():
        if policies is not None and record.policy not in selected:
            continue
        if record.policy not in specs:
            raise ValueError(f"unregistered policy {record.policy!r}; include its --plugin module")
        weights = models.path(record.policy, record.version) / "weights"
        ranked.append(Result(record.policy, record.version, evaluate(specs[record.policy], weights, evaluator)))
        found.add(record.policy)
    ranked.sort(key=lambda row: (row.evaluation.score, row.policy, row.version))
    return ranked, sorted(selected - found)


def render(
    results: list[Result], fmt: str, *, score_label: str = "score", metadata: dict[str, str] | None = None
) -> str:
    metadata = metadata or {}
    fields = list(dict.fromkeys(key for row in results for key in row.evaluation.metrics))
    header = ["rank", "policy", "version", score_label, *metadata, *fields]
    rows = [
        [str(i), row.policy, row.version, f"{row.evaluation.score:.6f}", *metadata.values()]
        + [f"{row.evaluation.metrics[key]:.6g}" if key in row.evaluation.metrics else "" for key in fields]
        for i, row in enumerate(results, 1)
    ]
    if fmt == "csv":
        buffer = StringIO()
        csv.writer(buffer, lineterminator="\n").writerows([header, *rows])
        return buffer.getvalue()
    return "".join("| " + " | ".join(row) + " |\n" for row in [header, ["---"] * len(header), *rows])
