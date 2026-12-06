"""Frame preprocessing and CPU inference for the steering/curvature CNN."""

# From https://github.com/DxMarch/inertia/blob/0bdca48c0080d6a9841065acb22a4f6d4a46a6fe/inertia/perception/learned.py

from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

CHECKPOINT = "learned-perception.pt"
HEIGHT = 120
WIDTH = 160


def model_pixels(frames: np.ndarray) -> np.ndarray:
    height, width = frames.shape[-3:-1]
    if (height, width) == (2 * HEIGHT, 2 * WIDTH):
        total = np.add(frames[..., ::2, ::2, :], frames[..., 1::2, ::2, :], dtype=np.uint16)
        total += frames[..., ::2, 1::2, :]
        total += frames[..., 1::2, 1::2, :]
        return np.asarray((total + 2) // 4, dtype=np.uint8)
    if (height, width) == (HEIGHT, WIDTH):
        return frames
    ys = np.arange(HEIGHT) * height // HEIGHT
    xs = np.arange(WIDTH) * width // WIDTH
    return np.asarray(frames[..., ys[:, None], xs[None, :], :])


class Perception:
    def __init__(self, weights_dir: Path) -> None:
        checkpoint = weights_dir / CHECKPOINT
        if checkpoint.resolve().parent != weights_dir.resolve() or not checkpoint.is_file():
            raise FileNotFoundError(f"missing staged checkpoint: {checkpoint}")
        # The default driver and its CI don't require torch.
        self.torch = import_module("torch")
        self.torch.set_num_threads(1)
        self.model: Any = self.torch.jit.load(str(checkpoint), map_location="cpu").eval()
        with self.torch.inference_mode():
            self.model(self.torch.zeros((1, HEIGHT, WIDTH, 3), dtype=self.torch.uint8))

    def predict(self, frame: np.ndarray) -> tuple[float, float]:
        pixels = model_pixels(frame)
        with self.torch.inference_mode():
            batch = self.torch.from_numpy(np.array(pixels, copy=True, order="C")).unsqueeze(0)
            steer, curvature = self.model(batch)[0].tolist()
        return float(steer), float(curvature)
