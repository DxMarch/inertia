"""Register the learned perception driver with the optional model factory."""

from importlib import import_module
from pathlib import Path
from typing import Protocol

from inertia.learned_driver import Driver
from inertia.training.learned_perception import fit_shards


class _Shard(Protocol):
    @property
    def path(self) -> Path: ...


def train(shards: tuple[_Shard, ...], weights_dir: Path, *, seed: int) -> None:
    torch = import_module("torch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = tuple(sorted(shard.path for shard in shards))
    fit_shards(paths, weights_dir, epochs=18, device=device, seed=seed)


PolicySpec = import_module("inertia.training.policies").PolicySpec
POLICIES = (PolicySpec("learned-perception", Driver, train),)
