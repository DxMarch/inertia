"""Benchmark Casimir's GP3 submission from its pinned external source and weights."""

import argparse
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from typing import Any, Protocol, cast
from unittest.mock import patch

from simulation.grand_prix.cli import load_driver
from simulation.grand_prix.policy import Action, Observation

from inertia.training.dataset import Shard
from inertia.training.model_registry import ModelRecord, ModelRegistry, write_record
from inertia.training.policies import Driver, PolicySpec

POLICY = "casimir-gp3"
SOURCE_REVISION = "9f161db5114bfaa2c080b7002495b6edb5ee3d36"
WEIGHTS_REVISION = "f783f86fa86e2604ae06ac6351ff4ec193cc9315"
WEIGHTS_SHA256 = {
    "driver_config.json": "2e6fe950069afbc3d08ead52bb8619390be66e8f0c74fffdfa0fff5c87fa759e",
    "inertia.weights.npz": "6d845d0ecfbf2a0a7fc8555f88cf349b2a1c26faecca8e075c0ac9e6bf881174",
}
_CHECKOUT_FILE = "casimir-checkout.txt"


def _check_checkout(checkout: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()

    if git("rev-parse", "HEAD") != SOURCE_REVISION or git("status", "--porcelain", "--", "driver.py", "inertia"):
        raise ValueError(f"Casimir checkout must have clean policy source at {SOURCE_REVISION}: {checkout}")
    if not (checkout / "driver.py").is_file() or not (checkout / "inertia" / "__init__.py").is_file():
        raise FileNotFoundError(f"Expected the repository root in the Casimir checkout: {checkout}")


class _ExternalDriver(Driver, Protocol):
    config: dict[str, float]

    def choose_starting_tyre(self, race_info: Mapping[str, Any]) -> str: ...


class CasimirDriver:
    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError("Casimir requires a staged factory artifact")
        checkout = Path((weights_dir.parent / _CHECKOUT_FILE).read_text().rstrip("\n"))
        _check_checkout(checkout)
        # Both repositories use the same top-level package. Restore factory modules
        # after loading; the pinned external driver holds its imports in module globals.
        with patch.dict(sys.modules), patch.object(sys, "path", sys.path.copy()):
            for name in tuple(sys.modules):
                if name == "driver" or name == "inertia" or name.startswith("inertia."):
                    del sys.modules[name]
            self._driver = cast(_ExternalDriver, load_driver(checkout, "driver:Drive", weights_dir).__self__)
        self._driver.config["practice_probe"] = 0.0

    def drive(self, observation: Observation) -> Action:
        return self._driver.drive(observation)

    def choose_starting_tyre(self, race_info: Mapping[str, Any]) -> str:
        return self._driver.choose_starting_tyre(race_info)


def _not_trainable(shards: tuple[Shard, ...], weights_dir: Path, *, seed: int) -> None:
    raise ValueError("Casimir GP3 is a fixed submission; import it with python -m inertia.training.casimir_policy")


POLICIES = (PolicySpec(POLICY, CasimirDriver, _not_trainable),)


def publish(checkout: Path, weights: Path, models: ModelRegistry) -> ModelRecord:
    checkout = checkout.resolve()
    _check_checkout(checkout)
    version = f"hf-{WEIGHTS_REVISION}"
    record = ModelRecord(POLICY, version, datetime.now(UTC).isoformat(), 0, "", {})
    with models.stage(POLICY, version) as stage:
        for name, expected in WEIGHTS_SHA256.items():
            target = stage / "weights" / name
            copyfile(weights / name, target)
            if sha256(target.read_bytes()).hexdigest() != expected:
                raise ValueError(f"{name} does not match crawall/inertia@{WEIGHTS_REVISION}")
        (stage / _CHECKOUT_FILE).write_text(f"{checkout}\n")
        write_record(stage, record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--registry", type=Path, default=Path("data/models"))
    args = parser.parse_args()
    record = publish(args.checkout, args.weights, ModelRegistry(args.registry))
    print(f"Registered {record.policy}/{record.version}")


if __name__ == "__main__":
    main()
