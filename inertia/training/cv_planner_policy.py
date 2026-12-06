"""Register the classical planner's fixed presets with the model factory."""

import json
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

from simulation.grand_prix.policy import Action, Observation

from inertia.driver import Driver
from inertia.perception.cv_planner import DEFAULT_PARAMS, PlannerParams
from inertia.training.dataset import Shard, pool_frame
from inertia.training.policies import PolicySpec

_PARAMS_FILE = "planner.json"


class BenchmarkDriver(Driver):
    def __init__(self, params: PlannerParams = DEFAULT_PARAMS) -> None:
        super().__init__()
        self.planner.params = params

    def load(self, weights_dir: Path | None) -> None:
        super().load(weights_dir)
        if weights_dir is not None:
            self.planner.params = PlannerParams(**json.loads((weights_dir / _PARAMS_FILE).read_text()))

    def drive(self, observation: Observation) -> Action:
        if observation.frame.shape == (240, 320, 3):
            previous = observation.previous_frame
            observation = replace(
                observation,
                frame=pool_frame(observation.frame),
                previous_frame=pool_frame(previous) if previous is not None else None,
            )
        return super().drive(observation)


def _stage_params(params: PlannerParams, shards: tuple[Shard, ...], weights_dir: Path, *, seed: int) -> None:
    (weights_dir / _PARAMS_FILE).write_text(json.dumps(asdict(params), indent=2) + "\n")


POLICIES = (
    PolicySpec(
        "cv-planner-untuned", partial(BenchmarkDriver, PlannerParams()), partial(_stage_params, PlannerParams())
    ),
    PolicySpec("cv-planner-tuned", BenchmarkDriver, partial(_stage_params, DEFAULT_PARAMS)),
)
