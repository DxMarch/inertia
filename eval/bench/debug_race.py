"""Debug: trace the first N ticks of a bench race (strikes, contacts, positions). Run via cloud_job/bench_debug.py."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ["/sim", "/bench"]
spec = json.loads(sys.argv[1])

import inertia.racesim.camera as camera  # noqa: E402
import inertia.racesim.race as race  # noqa: E402
from inertia.racesim.policies import load_policy  # noqa: E402

orig = camera.Look.sample.__func__
camera.Look.sample = classmethod(lambda cls, rng, style="dataset": orig(cls, rng, "dataset"))
driver = load_policy(Path(spec["code"]), "driver:Drive", Path(spec["weights"]))
params = dict(laps=10, opponents=spec.get("opponents", 3), grid_slot=spec.get("grid_slot", 3), pit_window=(2, 9),
              max_strikes=5, difficulty="hard", cutoff_s=spec.get("cutoff_s", 20.0))
params.update(spec.get("extra", {}))
config = race.RaceConfig(track=spec["track"], seed=spec["seed"], renderer="numpy", **params)

rows = []
orig_advance = race._advance


def advance(car, pose, agent, track, cfg, now):
    before = (car.strikes, car.wall_strikes, car.contact_strikes)
    coll = bool(getattr(agent, "in_collision", False))
    orig_advance(car, pose, agent, track, cfg, now)
    if (car.strikes, car.wall_strikes, car.contact_strikes) != before or coll:
        rows.append({"t": round(now, 2), "car": car.index, "bot": car.expert is not None, "coll_flag": coll,
                     "x": round(float(pose[0]), 2), "y": round(float(pose[1]), 2), "lat": round(car.lateral, 3),
                     "travelled": round(car.travelled, 2), "v": round(float(agent.state[3]), 2),
                     "strikes": car.strikes, "wall": car.wall_strikes, "contact": car.contact_strikes,
                     "off": car.off_track, "pit": car.pit_until is not None, "stops": car.stops, "pit_progress": round(car.pit_progress, 2), "pit_lat": round(car.pit_lateral, 2)})


race._advance = advance
ticks = []


def on_tick(tick, cars, poses):
    me = next(c for c in cars if c.expert is None)
    ticks.append({"t": round(tick * 0.05, 2), "me": (round(me.travelled, 2), round(me.lateral, 2), round(float(me.control[1]), 2), round(float(me.control[0]), 3), me.off_track),
                  "bots": [(round(c.travelled - me.travelled, 2), round(c.lateral, 2)) for c in cars if c is not me]})


res = race.run_race(driver, config, on_tick=on_tick)
print(json.dumps({"events": rows[:80], "n_events": len(rows), "ticks": [t for t in ticks if rows and rows[0]["t"] - 4 <= t["t"] <= rows[0]["t"] + 0.5][::2],
                  "result": {k: v for k, v in res.items() if k != "classification"}}))
