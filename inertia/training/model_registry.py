"""Versioned model artifacts on a filesystem, including a mounted Modal Volume."""

import json
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


def path_component(value: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", value):
        raise ValueError(f"invalid policy name or version: {value!r}")
    return value


@dataclass(frozen=True)
class ModelRecord:
    policy: str
    version: str
    created_at: str
    seed: int
    manifest_sha256: str
    metrics: dict[str, float | int]

    @classmethod
    def read(cls, path: Path) -> "ModelRecord":
        return cls(**json.loads(path.read_text()))


@dataclass(frozen=True)
class ModelRegistry:
    root: Path

    def path(self, policy: str, version: str) -> Path:
        return self.root / path_component(policy) / path_component(version)

    def list(self) -> list[ModelRecord]:
        return [
            ModelRecord.read(path)
            for path in sorted(self.root.glob("*/*/metadata.json"))
            if not any(part.startswith(".") for part in path.relative_to(self.root).parts)
        ]

    @contextmanager
    def stage(self, policy: str, version: str) -> Iterator[Path]:
        target = self.path(policy, version)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".training-", dir=target.parent) as temp:
            stage = Path(temp) / "model"
            stage.mkdir()
            (stage / "weights").mkdir()
            yield stage
            stage.rename(target)

    def fetch(self, policy: str, version: str, destination: Path) -> None:
        shutil.copytree(self.path(policy, version), destination)


def write_record(stage: Path, record: ModelRecord) -> None:
    (stage / "metadata.json").write_text(json.dumps(asdict(record), allow_nan=False, indent=2) + "\n")
