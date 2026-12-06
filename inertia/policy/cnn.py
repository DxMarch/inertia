"""NumPy inference for the inertia camera CNN (trained offline with PyTorch).

The checkpoint `inertia.weights.npz` holds float32 tensors with batch norm already folded into
the convolutions, plus a JSON `meta` string describing preprocessing and the layer layout.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

CHECKPOINT = "inertia.weights.npz"
FORMAT = "inertia-cnn-v1"

Weights = dict[str, np.ndarray]


def load_checkpoint(path: Path) -> tuple[dict[str, Any], Weights]:
    if not path.is_file():
        raise FileNotFoundError(f"stage {path.name} in the weights directory")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        weights = {key: np.ascontiguousarray(data[key], dtype=np.float32) for key in data.files if key != "meta"}
    if meta.get("format") != FORMAT:
        raise ValueError(f"expected checkpoint format {FORMAT}, got {meta.get('format')}")
    if not all(np.isfinite(w).all() for w in weights.values()):
        raise ValueError("non-finite weights in checkpoint")
    return meta, weights


class Network:
    """Conv stack (ReLU) → flatten → dense layers (ReLU) → linear output."""

    def __init__(self, meta: dict[str, Any], weights: Weights) -> None:
        self.meta = meta
        self.crop = meta["crop"]  # [top, bottom, left, right] in pooled pixels
        self.mean = np.asarray(meta["mean"], np.float32)
        self.inv_std = 1.0 / np.asarray(meta["std"], np.float32)
        self.convs: list[tuple[np.ndarray, np.ndarray, int, int]] = []
        for i, stride in enumerate(meta["strides"]):
            w = weights[f"conv{i}.weight"]  # (out, in, k, k)
            out_ch, in_ch, k, _ = w.shape
            # Patches are laid out (in, k, k) by sliding_window_view on an HWC tensor → reorder.
            self.convs.append(
                (np.ascontiguousarray(w.reshape(out_ch, in_ch * k * k).T), weights[f"conv{i}.bias"], k, int(stride))
            )
        self.dense: list[tuple[np.ndarray, np.ndarray]] = []
        i = 0
        while f"fc{i}.weight" in weights:
            self.dense.append((np.ascontiguousarray(weights[f"fc{i}.weight"].T), weights[f"fc{i}.bias"]))
            i += 1
        # PyTorch flattens CHW; we compute HWC, so permute the first dense layer's input rows once.
        c, h, w_ = meta["flat_chw"]
        order = np.arange(c * h * w_).reshape(c, h, w_).transpose(1, 2, 0).ravel()
        first_w, first_b = self.dense[0]
        self.extra_inputs = first_w.shape[0] - c * h * w_
        self.dense[0] = (np.ascontiguousarray(np.r_[first_w[order], first_w[c * h * w_ :]]), first_b)

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        # The model sees a 120x160 grid: 2x2-pool the 240x320 race camera, use 160x120 frames as is.
        h, w, _ = frame.shape
        p = h // 120
        if p < 1 or h != 120 * p or w != 160 * p:
            raise ValueError(f"unsupported frame shape {frame.shape}")
        pooled = (
            frame.astype(np.float32) if p == 1 else frame.reshape(120, p, 160, p, 3).mean(axis=(1, 3), dtype=np.float32)
        )
        top, bottom, left, right = self.crop
        x = pooled[top:bottom, left:right]
        return np.asarray((x * (1.0 / 255.0) - self.mean) * self.inv_std, dtype=np.float32)

    def forward(self, frame: np.ndarray, extra: Sequence[float] = ()) -> np.ndarray:
        x = self.preprocess(frame)  # HWC
        for w, b, k, s in self.convs:
            # NumPy accepts a tuple axis here; its stubs only allow one.
            win = sliding_window_view(x, (k, k), axis=(0, 1))[::s, ::s]  # type: ignore[call-overload]  # (Ho, Wo, C, k, k)
            ho, wo = win.shape[:2]
            x = win.reshape(ho * wo, -1) @ w
            x += b
            np.maximum(x, 0, out=x)
            x = x.reshape(ho, wo, -1)
        x = x.ravel()
        if self.extra_inputs:
            x = np.r_[x, np.asarray(extra, np.float32)]
        for j, (w, b) in enumerate(self.dense):
            x = x @ w + b
            if j < len(self.dense) - 1:
                np.maximum(x, 0, out=x)
        return x


class LearnedPolicy:
    """Predicts (steering rad, target speed m/s) from one camera frame and the current speed."""

    def __init__(self, weights_dir: Path) -> None:
        self.meta, weights = load_checkpoint(Path(weights_dir) / CHECKPOINT)
        self.net = Network(self.meta, weights)
        self.steer_index = int(self.meta["steer_index"])
        self.speed_index = int(self.meta["speed_index"])
        self.steer_scale = float(self.meta.get("steer_scale", 0.4))
        self.speed_scale = float(self.meta.get("speed_scale", 8.0))
        self.speed_input = bool(self.meta.get("speed_input", False))
        self.predict(np.zeros((240, 320, 3), np.uint8), 0.0)  # warm-up before the first timed action

    def predict(self, frame: np.ndarray, speed_mps: float) -> tuple[float, float]:
        extra = (speed_mps / self.speed_scale,) if self.speed_input else ()
        out = self.net.forward(frame, extra)
        steer = self.steer_scale * float(np.tanh(out[self.steer_index]))
        speed = self.speed_scale / (1.0 + float(np.exp(-out[self.speed_index])))
        return steer, speed
