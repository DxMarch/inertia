"""Solo laps that report how close the car gets to the track limits (not just pass/fail).

    uv run python -m inertia.training.dagger.margin_laps OUT.json --weights DIR [DIR ...] [--gains 0.9 1.0]

max_wheel_excess_m: largest wheel distance beyond the track edge (negative = margin left).
max_lateral_frac: largest |centre offset| / half-width on that side (1.0 = car centre on the edge).
"""

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from inertia.training.dagger.driver import load_driver
from inertia.training.dagger.rollout import rollout
from inertia.training.paths import TRACKS


def work(job: tuple[str, float, str, int]) -> dict[str, Any]:
    weights, gain, track, seed = job
    driver = load_driver(Path(weights), speed_gain=gain)
    summary, _ = rollout(track, driver=driver.drive, seed=seed, cutoff_s=130.0)
    return {**summary, "weights": Path(weights).name, "gain": gain}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--gains", nargs="+", type=float, default=[1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()
    jobs = list(itertools.product(a.weights, a.gains, TRACKS, a.seeds))
    with Pool(a.jobs) as pool:
        res = pool.map(work, jobs, chunksize=1)
    a.out.write_text(json.dumps(res, indent=1))

    def key(r: dict[str, Any]) -> tuple[str, float]:
        return r["weights"], r["gain"]

    for (w, g), group in itertools.groupby(sorted(res, key=key), key=key):
        rows = list(group)
        laps = {r["track"]: r["lap_time_s"] for r in rows}
        print(
            f"{w:12s} gain {g:4.2f}  valid {sum(r['valid'] for r in rows)}/{len(rows)}  "
            f"worst wheel excess {max(r['max_wheel_excess_m'] for r in rows):+.3f} m  "
            f"worst lateral frac {max(r['max_lateral_frac'] for r in rows):.2f}  laps {laps}"
        )


if __name__ == "__main__":
    main()
