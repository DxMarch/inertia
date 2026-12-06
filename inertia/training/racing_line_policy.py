"""Register the online racing-line driver for simulator comparisons."""

from pathlib import Path

from inertia.racing_line.driver import Driver
from inertia.training.dataset import Shard
from inertia.training.policies import PolicySpec


def _stage(shards: tuple[Shard, ...], weights_dir: Path, *, seed: int) -> None:
    (weights_dir / "policy.txt").write_text("racing-line\n", encoding="utf-8")


POLICIES = (PolicySpec("racing-line", Driver, _stage),)
