# mypy: disable-error-code="import-not-found"
"""Plug-in for the optional inertia model factory."""

from pathlib import Path

from inertia.perception.e2e_imitation import Driver
from inertia.training.dataset import Shard
from inertia.training.policies import PolicySpec


def train(shards: tuple[Shard, ...], weights_dir: Path, *, seed: int) -> None:
    import torch

    from inertia.training.e2e_imitation import DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, export, fit, read_shards, shard_size

    inputs = tuple((shard.path, shard.renderer, shard_size(shard.path)) for shard in shards)
    frames, states, targets, _ = read_shards(inputs, "train")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = fit(frames, states, targets, epochs=DEFAULT_EPOCHS, batch_size=DEFAULT_BATCH_SIZE, seed=seed, device=device)
    export(model, weights_dir)


POLICIES = (PolicySpec("e2e-imitation", Driver, train),)
