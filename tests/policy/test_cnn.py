import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from inertia.policy.cnn import CHECKPOINT, FORMAT, LearnedPolicy, limit_blas_threads, load_checkpoint

CROP = [40, 120, 0, 160]  # pooled rows 40..120, all columns: 80x160
STRIDES = [4, 2]
KERNELS = [5, 3]


def write_checkpoint(weights_dir: Path, *, speed_input: bool = True, seed: int = 0) -> dict[str, np.ndarray]:
    """A tiny random network in the PyTorch layout the training code exports."""
    rng = np.random.default_rng(seed)
    weights: dict[str, np.ndarray] = {}
    channels, h, w = 3, CROP[1] - CROP[0], CROP[3] - CROP[2]
    for i, (k, s) in enumerate(zip(KERNELS, STRIDES, strict=True)):
        out = 4 * (i + 1)
        weights[f"conv{i}.weight"] = rng.normal(0, 0.1, (out, channels, k, k)).astype(np.float32)
        weights[f"conv{i}.bias"] = rng.normal(0, 0.1, out).astype(np.float32)
        channels, h, w = out, (h - k) // s + 1, (w - k) // s + 1
    flat = channels * h * w + (1 if speed_input else 0)
    weights["fc0.weight"] = rng.normal(0, 0.05, (8, flat)).astype(np.float32)
    weights["fc0.bias"] = rng.normal(0, 0.1, 8).astype(np.float32)
    weights["fc1.weight"] = rng.normal(0, 0.3, (2, 8)).astype(np.float32)
    weights["fc1.bias"] = np.zeros(2, np.float32)
    meta = {
        "format": FORMAT,
        "crop": CROP,
        "pool": 2,
        "mean": [0.5, 0.5, 0.5],
        "std": [0.25, 0.25, 0.25],
        "strides": STRIDES,
        "flat_chw": [channels, h, w],
        "steer_index": 0,
        "speed_index": 1,
        "speed_input": speed_input,
    }
    np.savez(weights_dir / CHECKPOINT, meta=np.array(json.dumps(meta)), **weights)
    return weights


def reference_forward(weights: dict[str, np.ndarray], frame: np.ndarray, extra: tuple[float, ...]) -> np.ndarray:
    """Straightforward CHW forward pass, as PyTorch computes it."""
    pooled = frame.reshape(120, 2, 160, 2, 3).astype(np.float64).mean(axis=(1, 3))
    x = ((pooled[CROP[0] : CROP[1], CROP[2] : CROP[3]] / 255.0 - 0.5) / 0.25).transpose(2, 0, 1)
    for i, s in enumerate(STRIDES):
        w, b = weights[f"conv{i}.weight"], weights[f"conv{i}.bias"]
        k = w.shape[-1]
        win = sliding_window_view(x, (k, k), axis=(1, 2))[:, ::s, ::s]  # (C, Ho, Wo, k, k)
        x = np.maximum(np.einsum("chwij,ocij->ohw", win, w) + b[:, None, None], 0)
    v = np.r_[x.ravel(), extra]
    v = np.maximum(weights["fc0.weight"] @ v + weights["fc0.bias"], 0)
    return np.asarray(weights["fc1.weight"] @ v + weights["fc1.bias"])


class LearnedPolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_matches_pytorch_layout(self):
        weights = write_checkpoint(self.dir)
        policy = LearnedPolicy(self.dir)
        frame = np.random.default_rng(1).integers(0, 256, (240, 320, 3), dtype=np.uint8)
        out = policy.net.forward(frame, (3.0 / 8.0,))
        np.testing.assert_allclose(out, reference_forward(weights, frame, (3.0 / 8.0,)), rtol=1e-4, atol=1e-4)

    def test_accepts_both_camera_sizes(self):
        write_checkpoint(self.dir, speed_input=False)
        policy = LearnedPolicy(self.dir)
        big = np.random.default_rng(2).integers(0, 256, (240, 320, 3), dtype=np.uint8)
        small = big.reshape(120, 2, 160, 2, 3).mean(axis=(1, 3))
        np.testing.assert_allclose(policy.net.forward(big), policy.net.forward(small), rtol=1e-4, atol=1e-4)
        with self.assertRaises(ValueError):
            policy.net.forward(np.zeros((100, 100, 3), np.uint8))

    def test_outputs_stay_in_range(self):
        write_checkpoint(self.dir)
        policy = LearnedPolicy(self.dir)
        steer, speed = policy.predict(np.full((240, 320, 3), 200, np.uint8), 4.0)
        self.assertLessEqual(abs(steer), 0.4)
        self.assertTrue(0.0 <= speed <= 8.0)

    def test_fast_pooling_matches_mean_pooling(self):
        write_checkpoint(self.dir)
        net = LearnedPolicy(self.dir).net
        frame = np.random.default_rng(1).integers(0, 256, (240, 320, 3), dtype=np.uint8)
        top, bottom, left, right = CROP
        pooled = frame.reshape(120, 2, 160, 2, 3).mean(axis=(1, 3), dtype=np.float64)[top:bottom, left:right]
        expected = (pooled / 255.0 - 0.5) / 0.25
        np.testing.assert_allclose(net.preprocess(frame), expected, atol=1e-5)
        small = frame[::2, ::2]
        expected_small = (small[top:bottom, left:right] / 255.0 - 0.5) / 0.25
        np.testing.assert_allclose(net.preprocess(small), expected_small, atol=1e-5)

    def test_limits_blas_threads_at_load(self):
        write_checkpoint(self.dir)
        policy = LearnedPolicy(self.dir)
        self.assertIsInstance(policy.blas_single_thread, bool)
        self.assertIs(limit_blas_threads(), policy.blas_single_thread)  # safe to call again

    def test_rejects_missing_or_bad_checkpoints(self):
        with self.assertRaises(FileNotFoundError):
            load_checkpoint(self.dir / CHECKPOINT)
        np.savez(self.dir / CHECKPOINT, meta=np.array(json.dumps({"format": "other"})))
        with self.assertRaises(ValueError):
            load_checkpoint(self.dir / CHECKPOINT)


if __name__ == "__main__":
    unittest.main()
