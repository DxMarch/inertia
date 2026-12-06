# mypy: disable-error-code="import-not-found"
"""Train and export the camera-and-state behavior cloning model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from inertia.perception.e2e_inputs import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    SKY_ROWS,
    SPEED_SCALE,
    STATE_SIZE,
    STEERING_SCALE,
    WEIGHTS_FILE,
    camera_input,
    state_input,
)

DEFAULT_EPOCHS = 20
DEFAULT_BATCH_SIZE = 128


class Policy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        channels = (3, 16, 24, 32, 48)
        layers: list[nn.Module] = []
        for inp, out in zip(channels[:-1], channels[1:], strict=True):
            layers.extend((nn.Conv2d(inp, out, 5 if inp == 3 else 3, 2, 2 if inp == 3 else 1), nn.SiLU()))
        self.encoder = nn.Sequential(*layers, nn.Flatten())
        output_height = (IMAGE_HEIGHT - SKY_ROWS + 15) // 16
        output_width = (IMAGE_WIDTH + 15) // 16
        self.controls = nn.Sequential(
            nn.Linear(channels[-1] * output_height * output_width + STATE_SIZE, 96), nn.SiLU(), nn.Linear(96, 2)
        )

    def forward(self, frames: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(frames.float() / 255.0 - 0.5)
        raw = self.controls(torch.cat((encoded, state), dim=1))
        return torch.stack((raw[:, 0].tanh(), raw[:, 1].sigmoid()), dim=1)


def split_shards(root: Path, split: str) -> tuple[tuple[Path, str, int], ...]:
    manifest = json.loads((root / "manifest.json").read_text())
    shard_names = manifest["split"][split]["shards"]
    shard_meta = {shard["path"]: shard for shard in manifest["shards"]}
    return tuple(
        (root / "shards" / name, shard_meta[name]["renderer"], shard_meta[name]["frames"]) for name in shard_names
    )


def shard_size(path: Path) -> int:
    with np.load(path, allow_pickle=False) as data:
        return len(data["actions"])


def read_shards(
    shards: tuple[tuple[Path, str, int], ...], label: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    count = sum(size for _, _, size in shards)
    if not count:
        raise ValueError(f"no {label} frames")
    frames = np.empty((count, 3, IMAGE_HEIGHT - SKY_ROWS, IMAGE_WIDTH), dtype=np.uint8)
    states = np.empty((len(frames), STATE_SIZE), dtype=np.float32)
    targets = np.empty((len(frames), 2), dtype=np.float32)
    godot = np.empty(len(frames), dtype=np.bool_)
    offset = 0
    for path, renderer, size in shards:
        sl = slice(offset, offset + size)
        with np.load(path, allow_pickle=False) as data:
            frames[sl] = camera_input(data["frames"])
            states[sl] = state_input(data["speeds"], data["tyre_wear"], data["opponents_ahead"])
            targets[sl] = data["actions"] / np.array([STEERING_SCALE, SPEED_SCALE], dtype=np.float32)
        godot[sl] = renderer == "godot"
        offset += size
    print(f"loaded {label}: {len(frames)} frames ({godot.sum()} Godot)", flush=True)
    return torch.from_numpy(frames), torch.from_numpy(states), torch.from_numpy(targets), torch.from_numpy(godot)


def augment(frames: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    device = frames.device
    flip = torch.rand(len(frames), device=device) < 0.5
    frames = torch.where(flip[:, None, None, None], frames.flip((-1,)), frames).float()
    gain = torch.rand((len(frames), 1, 1, 1), device=device) * 0.4 + 0.8
    tint = torch.rand((len(frames), 3, 1, 1), device=device) * 24.0 - 12.0
    targets = targets.clone()
    targets[:, 0] = torch.where(flip, -targets[:, 0], targets[:, 0])
    return (frames * gain + tint).clamp_(0, 255), targets


@torch.inference_mode()
def evaluate(
    model: Policy,
    split: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> dict[str, dict[str, float | int]]:
    model.eval()
    frames, states, targets, godot = split
    predictions = torch.cat(
        [
            model(fr.to(device), st.to(device)).cpu()
            for fr, st in zip(frames.split(batch_size), states.split(batch_size), strict=True)
        ]
    )
    errors = (predictions - targets) * torch.tensor([STEERING_SCALE, SPEED_SCALE])
    groups = {"all": errors, "godot": errors[godot], "numpy": errors[~godot]}
    metrics = {}
    for name, err in groups.items():
        if len(err):
            mae = err.abs().mean(dim=0)
            rmse = err.square().mean(dim=0).sqrt()
            metrics[name] = {
                "frames": len(err),
                "steer_mae_rad": mae[0].item(),
                "speed_mae_mps": mae[1].item(),
                "steer_rmse_rad": rmse[0].item(),
                "speed_rmse_mps": rmse[1].item(),
            }
    return metrics


def fit(
    frames: torch.Tensor,
    states: torch.Tensor,
    targets: torch.Tensor,
    *,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    recovery_frames: int = 0,
    recovery_repeats: int = 1,
) -> Policy:
    if min(epochs, batch_size, recovery_repeats) < 1:
        raise ValueError("epochs, batch size and recovery repeats must be positive")
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    model = Policy()
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00005)
    samples = torch.arange(len(frames))
    if recovery_frames:
        samples = torch.cat((samples, samples[-recovery_frames:].repeat(recovery_repeats - 1)))
    for epoch in range(epochs):
        loss_total = torch.zeros((), device=device)
        for indices in samples[torch.randperm(len(samples))].split(batch_size):
            batch, labels = augment(frames[indices].to(device), targets[indices].to(device))
            pred = model(batch, states[indices].to(device))
            losses = F.smooth_l1_loss(pred, labels, beta=0.1, reduction="none")
            loss = (losses[:, 0] + losses[:, 1]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_total += loss.detach() * len(indices)
        scheduler.step()
        print(f"epoch {epoch + 1}/{epochs}: loss={loss_total.item() / len(samples):.5f}", flush=True)

    return model


def export(model: Policy, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    torch.jit.script(model.cpu().eval()).save(str(output / WEIGHTS_FILE))


def train(
    root: Path,
    output: Path,
    epochs: int,
    batch_size: int,
    seed: int,
    device_name: str,
    *,
    recovery_dir: Path | None = None,
    recovery_repeats: int = 1,
) -> None:
    device = torch.device(device_name)
    recovery: tuple[tuple[Path, str, int], ...] = ()
    if recovery_dir is not None:
        recovery = tuple((path, "numpy", shard_size(path)) for path in sorted(recovery_dir.glob("*.npz")))
        if not recovery:
            raise ValueError(f"no recovery shards in {recovery_dir}")
    recovery_frames = sum(size for _, _, size in recovery)
    print(f"recovery frames: {recovery_frames} x {recovery_repeats}", flush=True)
    frames, states, targets, _ = read_shards(split_shards(root, "train") + recovery, "train")
    model = fit(
        frames,
        states,
        targets,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        device=device,
        recovery_frames=recovery_frames,
        recovery_repeats=recovery_repeats,
    )
    del frames, states, targets
    metrics = evaluate(model, read_shards(split_shards(root, "test"), "test"), batch_size, device)
    print(json.dumps(metrics, indent=2), flush=True)
    export(model, output)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/gp-dataset"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--recovery-dir", type=Path)
    parser.add_argument("--recovery-repeats", type=int, default=1)
    args = parser.parse_args()
    train(
        args.dataset,
        args.output,
        args.epochs,
        args.batch_size,
        args.seed,
        args.device,
        recovery_dir=args.recovery_dir,
        recovery_repeats=args.recovery_repeats,
    )


if __name__ == "__main__":
    main()
