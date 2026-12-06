"""Fit a tiny two-head CNN to the garage steering and curvature labels."""

import argparse
import json
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from inertia.perception.learned import CHECKPOINT, HEIGHT, WIDTH, model_pixels


def _load_shards(paths: tuple[Path, ...]) -> tuple[np.ndarray, np.ndarray]:
    size = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            size += len(shard["actions"])
    images = np.empty((size, HEIGHT, WIDTH, 3), dtype=np.uint8)
    labels = np.empty((size, 2), dtype=np.float32)
    offset = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            frames = shard["frames"]
            targets = np.column_stack((shard["actions"][:, 0], np.abs(shard["curvature_per_m"])))
            valid = np.isfinite(targets).all(axis=1)
            end = offset + int(valid.sum())
            images[offset:end] = model_pixels(frames if valid.all() else frames[valid])
            labels[offset:end] = targets[valid]
            offset = end
    if not offset:
        raise ValueError("No labelled frames in supplied shards")
    return images[:offset], labels[:offset]


def _model(torch: Any) -> Any:
    nn = torch.nn

    class PerceptionCNN(nn.Module):  # type: ignore[name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=(1, 2), padding=2),
                nn.BatchNorm2d(16),
                nn.SiLU(),
                nn.Conv2d(16, 24, 3, stride=2, padding=1),
                nn.BatchNorm2d(24),
                nn.SiLU(),
                nn.Conv2d(24, 32, 3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.SiLU(),
                nn.Conv2d(32, 48, 3, stride=2, padding=1),
                nn.BatchNorm2d(48),
                nn.SiLU(),
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(48 * 8 * 10, 96), nn.SiLU(), nn.Linear(96, 2))

        def forward(self, images: Any) -> Any:
            pixels = images[:, 40:104].permute(0, 3, 1, 2).float() / 255
            if self.training:
                jitter_shape = (pixels.shape[0], 3, 1, 1)
                gain = 0.8 + 0.4 * torch.rand(jitter_shape, device=pixels.device)
                bias = 0.16 * (torch.rand(jitter_shape, device=pixels.device) - 0.5)
                pixels = (pixels * gain + bias).clamp(0, 1)
            out = self.head(self.encoder(pixels))
            return torch.stack((0.4 * out[:, 0].tanh(), 0.05 * torch.nn.functional.softplus(out[:, 1])), dim=1)

    return PerceptionCNN()


def fit_shards(
    paths: tuple[Path, ...],
    output: Path,
    *,
    epochs: int,
    device: str,
    seed: int,
    test_paths: tuple[Path, ...] = (),
) -> None:
    torch = import_module("torch")
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    print(f"Loading {len(paths)} training shards on {device}", flush=True)
    images, labels = _load_shards(paths)
    print(f"Loaded {len(images)} training frames", flush=True)
    model = _model(torch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0001)
    batch_size = 128
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(images))
        total_loss = torch.zeros((), device=device)
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            frames = torch.from_numpy(images[indices]).to(device)
            targets = torch.from_numpy(labels[indices]).to(device)
            flip = torch.rand(len(indices), device=device) < 0.5
            frames = torch.where(flip[:, None, None, None], frames.flip(2), frames)
            targets[:, 0] = torch.where(flip, -targets[:, 0], targets[:, 0])
            estimate = model(frames)
            error = torch.stack(((estimate[:, 0] - targets[:, 0]) / 0.10, (estimate[:, 1] - targets[:, 1]) / 0.07))
            loss = torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(indices)
        schedule.step()
        print(f"Epoch {epoch + 1}/{epochs} train loss: {total_loss.item() / len(order):.5f}", flush=True)

    model.eval()
    if test_paths:
        del images, labels
        test_images, test_labels = _load_shards(test_paths)
        with torch.inference_mode():
            total_error = torch.zeros(2, device=device)
            for start in range(0, len(test_images), batch_size):
                frames = torch.from_numpy(test_images[start : start + batch_size]).to(device)
                targets = torch.from_numpy(test_labels[start : start + batch_size]).to(device)
                total_error += (model(frames) - targets).abs().sum(dim=0)
            steer_mae, curvature_mae = (total_error / len(test_images)).tolist()
        print(f"Held-out MAE: steering={steer_mae:.5f} rad; curvature={curvature_mae:.5f} 1/m", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    example = torch.zeros((1, HEIGHT, WIDTH, 3), dtype=torch.uint8)
    exported = torch.jit.freeze(torch.jit.trace(model.cpu(), example))
    exported.save(str(output / CHECKPOINT))


def train(dataset: Path, output: Path, *, epochs: int, device: str, seed: int = 42) -> None:
    splits = json.loads((dataset / "manifest.json").read_text())["split"]
    paths = tuple(dataset / "shards" / name for name in splits["train"]["shards"])
    test_paths = tuple(dataset / "shards" / name for name in splits["test"]["shards"])
    fit_shards(paths, output, epochs=epochs, device=device, seed=seed, test_paths=test_paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train(args.dataset, args.output, epochs=args.epochs, device=args.device)


if __name__ == "__main__":
    main()
