"""Check that NumPy inference reproduces the PyTorch outputs saved at export time.

uv run python -m inertia.training.check_port <run dir with inertia.weights.npz and reference.npz>
"""

import sys
from pathlib import Path

import numpy as np

from inertia.policy.cnn import CHECKPOINT, Network, load_checkpoint

weights = Path(sys.argv[1])
meta, w = load_checkpoint(weights / CHECKPOINT)
net = Network(meta, w)
with np.load(weights / "reference.npz") as ref:
    worst = 0.0
    for f120, s, out in zip(ref["frames120"], ref["speeds"], ref["out"], strict=True):
        frame = f120.repeat(2, 0).repeat(2, 1)  # 2x2 pooling of this recovers f120 exactly
        extra = (s / meta["speed_scale"],) if meta.get("speed_input") else ()
        worst = max(worst, float(np.abs(net.forward(frame, extra) - out).max()))
print("max |numpy - torch| =", worst)
assert worst < 1e-3, "NumPy port does not match PyTorch"
print("port OK")
