"""Oracle (privileged expert) laps over a grid of expert limits. Writes results JSON.

    <sim venv>/bin/python research/scripts/dagger/oracle_laps.py out.json --lat 4.2 6 8 --brake 5.6 8
"""
import argparse
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rollout import rollout  # noqa: E402

TRACKS = ["Spielberg", "Silverstone", "Spa", "Zandvoort"]


def work(job):
    track, lat, brake, vmax = job
    summary, _ = rollout(track, expert_kwargs=dict(lateral_accel=lat, braking=brake, max_speed=vmax))
    summary.update(lat=lat, brake=brake, vmax=vmax)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--lat", nargs="+", type=float, default=[4.2, 6.0, 8.0])
    ap.add_argument("--brake", nargs="+", type=float, default=[5.6])
    ap.add_argument("--vmax", type=float, default=8.0)
    ap.add_argument("--jobs", type=int, default=14)
    args = ap.parse_args()
    jobs = [(t, l, b, args.vmax) for l, b in itertools.product(args.lat, args.brake) for t in TRACKS]
    with Pool(args.jobs) as pool:
        results = pool.map(work, jobs, chunksize=1)
    args.out.write_text(json.dumps(results, indent=1))
    for r in results:
        print(f"{r['track']:12s} lat {r['lat']:4.1f} brake {r['brake']:4.1f}  {r['reason']:11s} lap {r['lap_time_s']}  exc {r['track_limit_excursions']}")


if __name__ == "__main__":
    main()
