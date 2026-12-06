"""Register the classical planner's fixed presets with the model factory."""

import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

from inertia.perception.cv_planner import DEFAULT_PARAMS, Driver, PlannerParams
from inertia.training.dataset import Shard
from inertia.training.policies import PolicySpec

_PARAMS_FILE = "planner.json"


class BenchmarkDriver(Driver):
    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is not None:
            self.params = PlannerParams(**json.loads((weights_dir / _PARAMS_FILE).read_text()))


def _stage_params(params: PlannerParams, shards: tuple[Shard, ...], weights_dir: Path, *, seed: int) -> None:
    (weights_dir / _PARAMS_FILE).write_text(json.dumps(asdict(params), indent=2) + "\n")


POLICIES = (
    PolicySpec(
        "cv-planner-untuned", partial(BenchmarkDriver, PlannerParams()), partial(_stage_params, PlannerParams())
    ),
    PolicySpec("cv-planner-tuned", BenchmarkDriver, partial(_stage_params, DEFAULT_PARAMS)),
)
