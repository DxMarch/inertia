"""Compare cv_planner with the teacher labels on dataset frames (open loop).

From the repo root:  PYTHONPATH=. python research/scripts/eval_cv.py $GP_DATASET/shards/Silverstone_map_reference.npz ...
"""
import sys, time
import numpy as np
from participants import cv_planner as cv
from simulation.grand_prix.policy import Observation

for path in sys.argv[1:]:
    with np.load(path, allow_pickle=False) as d:
        keep = np.arange(0, len(d["frames"]), max(1, len(d["frames"]) // 600))
        frames, speeds, actions = d["frames"][keep], d["speeds"][keep], d["actions"][keep]
        full_a, full_s = d["actions"], d["speeds"]
        rec = d["is_recovery"][keep] if "is_recovery" in d else np.zeros(len(keep), bool)
        renderer = d["renderer"] if "renderer" in d else None
    drv = cv.Driver(); out, times, seen = [], [], []
    for f, s in zip(frames, speeds):
        t = time.perf_counter(); a = drv.drive(Observation(f, float(s), 0, "practice")); times.append(time.perf_counter() - t)
        out.append((a.steering_rad, a.target_speed_mps))
        x, _ = cv._centerline(f); seen.append(x[-1] if len(x) else 0)
    out = np.array(out); m = ~rec.astype(bool)
    print(path, frames.shape, renderer, "n", m.sum())
    print(" teacher speed pct50/95/max", np.percentile(full_a[:, 1], [50, 95, 100]).round(2), "meas speed max", full_s.max().round(2), "teacher |steer| max", np.abs(full_a[:, 0]).max().round(3))
    print(" steer corr %.2f mae %.3f sign-agree(|t|>.05) %.2f" % (np.corrcoef(out[m, 0], actions[m, 0])[0, 1], np.abs(out[m, 0] - actions[m, 0]).mean(), (np.sign(out[m, 0]) == np.sign(actions[m, 0]))[np.abs(actions[m, 0]) > .05].mean()))
    print(" planner speed pct10/50/95", np.percentile(out[m, 1], [10, 50, 95]).round(2), "road seen m pct10/50/90", np.percentile(seen, [10, 50, 90]), "none", np.mean(np.array(seen) == 0).round(3))
    r = rec.astype(bool)
    if r.sum() > 10:
        print(" RECOVERY n", r.sum(), "steer corr %.2f mae %.3f sign %.2f" % (np.corrcoef(out[r, 0], actions[r, 0])[0, 1], np.abs(out[r, 0] - actions[r, 0]).mean(), (np.sign(out[r, 0]) == np.sign(actions[r, 0]))[np.abs(actions[r, 0]) > .05].mean()))
    print(" ms p50/p99", (np.percentile(times, [50, 99]) * 1000).round(2))
