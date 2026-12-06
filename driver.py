"""Official entry point (`driver:Drive`). The runner imports this from the repo root."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simulation.grand_prix.policy import Action, Observation

from inertia.driver import Driver
from inertia.lap_memory_driver import Driver as LapMemoryDriver
from inertia.learned_driver import Driver as LearnedDriver
from inertia.perception.cv_planner import PlannerParams
from inertia.perception.e2e_imitation import Driver as ImitationDriver
from inertia.perception.learned import CHECKPOINT
from inertia.racing_line.driver import Driver as RacingLineDriver


class Drive:
    def __init__(self) -> None:
        self._policy = Driver()

    def load(self, weights_dir: Path | None) -> None:
        name = "cv-planner-tuned"
        if weights_dir is not None:
            selector = weights_dir / "policy.txt"
            if selector.resolve().parent != weights_dir.resolve():
                raise ValueError("policy.txt must be inside the staged weights directory")
            if selector.exists():
                name = selector.read_text(encoding="utf-8").strip()
            elif (weights_dir / CHECKPOINT).is_file():
                name = "learned-perception"

        policy: Driver
        if name == "cv-planner-tuned":
            policy = Driver()
        elif name == "cv-planner-untuned":
            policy = Driver(PlannerParams())
        elif name == "learned-perception":
            policy = LearnedDriver()
        elif name == "learned-residual-ppo":
            if weights_dir is None or not (weights_dir / "actor.pt").is_file():
                raise FileNotFoundError("learned-residual-ppo requires actor.pt in the staged weights directory")
            from inertia.perception.learned_residual import Driver as ResidualDriver

            policy = ResidualDriver()
        elif name == "lap-memory":
            policy = LapMemoryDriver()
        elif name == "racing-line":
            policy = RacingLineDriver()
        elif name == "e2e-imitation":
            policy = ImitationDriver()
        else:
            raise ValueError(f"unknown policy in policy.txt: {name!r}")
        policy.load(weights_dir)
        self._policy = policy

    def choose_starting_tyre(self, race_info: Mapping[str, Any]) -> str:
        return self._policy.choose_starting_tyre(race_info)

    def drive(self, observation: Observation) -> Action:
        return self._policy.drive(observation)
