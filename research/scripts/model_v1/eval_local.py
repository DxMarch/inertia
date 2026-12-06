"""Open-loop comparison on held-out shards: learned NumPy model vs cv_planner vs teacher labels.

From the repo root, in an env with numpy and the public sim installed:
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python research/scripts/model_v1/eval_local.py WEIGHTS_DIR [shards...]   # default shards: $GP_DATASET/shards/Zandvoort_*
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

from participants import cv_planner as cv
from participants.learned_policy import LearnedPolicy
from simulation.grand_prix.policy import Observation

weights = Path(sys.argv[1])
paths = sys.argv[2:] or sorted(str(p) for p in Path(os.environ.get("GP_DATASET", "dataset"), "shards").glob("Zandvoort_*.npz")
                                if "overtake" not in p.name)
policy = LearnedPolicy(weights)

# Port check against PyTorch reference outputs, if present.
ref = weights / "reference.npz"
if ref.is_file():
    print("(reference.npz present; checked separately in check_port.py)")


def stats(pred, target, mask):
    if mask.sum() < 10:
        return "n/a"
    p, t = pred[mask], target[mask]
    big = np.abs(t) > 0.05
    return "mae %.3f corr %.2f sign %.2f" % (np.abs(p - t).mean(), np.corrcoef(p, t)[0, 1],
                                            (np.sign(p) == np.sign(t))[big].mean() if big.any() else np.nan)


times = []
for path in paths:
    with np.load(path, allow_pickle=False) as d:
        n = len(d["frames"])
        keep = np.arange(0, n, max(1, n // 500))
        frames, speeds, actions = d["frames"][keep], d["speeds"][keep], d["actions"][keep]
        rec = d["is_recovery"][keep].astype(bool)
    learned, planner = [], []
    drv = cv.Driver()
    for f, s in zip(frames, speeds):
        t = time.perf_counter()
        learned.append(policy.predict(f, float(s)))
        times.append(time.perf_counter() - t)
        a = drv.drive(Observation(f, float(s), 0, "practice"))
        planner.append((a.steering_rad, a.target_speed_mps))
    learned, planner = np.array(learned), np.array(planner)
    every = np.ones(len(keep), bool)
    print(Path(path).name, "n", len(keep), "recovery", int(rec.sum()))
    print("   steer  learned:", stats(learned[:, 0], actions[:, 0], every), "| cv:", stats(planner[:, 0], actions[:, 0], every))
    if rec.any() and (~rec).any():
        print("   recov  learned:", stats(learned[:, 0], actions[:, 0], rec), "| cv:", stats(planner[:, 0], actions[:, 0], rec))
    print("   speed  teacher p10/50/90", np.percentile(actions[:, 1], [10, 50, 90]).round(2),
          "learned", np.percentile(learned[:, 1], [10, 50, 90]).round(2),
          "cv", np.percentile(planner[:, 1], [10, 50, 90]).round(2))
print("learned predict ms p50/p99/max", (np.percentile(times, [50, 99, 100]) * 1000).round(2))
