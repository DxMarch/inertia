"""Oracle (privileged expert) laps over a grid of expert limits. Writes results JSON.

uv run python -m inertia.training.dagger.oracle_laps out.json --lat 4.2 6 8 --brake 5.6 8
"""

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from inertia.training.dagger.rollout import rollout
from inertia.training.paths import TRACKS


def work(job: tuple[str, float, float, float]) -> dict[str, Any]:
    track, lat, brake, vmax = job
    summary, _ = rollout(track, expert_kwargs={"lateral_accel": lat, "braking": brake, "max_speed": vmax})
    return {**summary, "lat": lat, "brake": brake, "vmax": vmax}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--lat", nargs="+", type=float, default=[4.2, 6.0, 8.0])
    ap.add_argument("--brake", nargs="+", type=float, default=[5.6])
    ap.add_argument("--vmax", type=float, default=8.0)
    ap.add_argument("--jobs", type=int, default=14)
    args = ap.parse_args()
    jobs = [(t, lat, b, args.vmax) for lat, b in itertools.product(args.lat, args.brake) for t in TRACKS]
    with Pool(args.jobs) as pool:
        results = pool.map(work, jobs, chunksize=1)
    args.out.write_text(json.dumps(results, indent=1))
    for r in results:
        print(
            f"{r['track']:12s} lat {r['lat']:4.1f} brake {r['brake']:4.1f}  {r['reason']:11s} "
            f"lap {r['lap_time_s']}  exc {r['track_limit_excursions']}"
        )


if __name__ == "__main__":
    main()
