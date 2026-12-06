"""Sanity checks for the cv policy path of the driver (latency, clamps, lost-road fallback, pit rules).

Run from the repo root:  GP_DATASET=<dir with shards/> PYTHONPATH=. python research/scripts/test_baseline.py
Needs numpy and the public simulator package (`pip install git+https://github.com/Zakee47/cognition-grand-prix-sim.git`).
"""
import json
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from driver import Drive
from simulation.grand_prix.policy import Observation

weights = Path(tempfile.mkdtemp())
(weights / "driver_config.json").write_text(json.dumps({"speed_cap": 5.4, "lost_speed": 1.5, "policy": "cv"}))
d = Drive(); d.load(weights)
shard = Path(os.environ.get("GP_DATASET", "dataset")) / "shards" / "Silverstone_vision_lap.npz"
with np.load(shard, allow_pickle=False) as s:
    frames, speeds = s["frames"], s["speeds"]
times = []
for f, v in zip(frames, speeds):
    t = time.perf_counter(); a = d.drive(Observation(f, float(v), 0, "practice")); times.append(time.perf_counter() - t)
    assert np.isfinite(a.steering_rad) and 0 < a.target_speed_mps <= 5.4 and not a.pit_request
print("frames", len(frames), "ms p99/max", np.percentile(times, 99) * 1000, max(times) * 1000)
black = d.drive(Observation(np.zeros((240, 320, 3), np.uint8), 0.0, 0, "practice")); assert black.target_speed_mps == 1.5
sit = lambda **k: NS(**{"pit_window_open": True, "mandatory_stop_served": False, "compounds_used": ("medium",),
                        "tyre_compound": "medium", "grip_fraction": 1.0, **k})
for kw in ({}, {"mandatory_stop_served": True}, {"pit_window_open": False}):
    a = d.drive(Observation(frames[0], 3.0, 0, "practice", situation=sit(**kw))); print(kw, a.pit_request, a.pit_compound)
assert Drive().load(None) is None
print("OK")
