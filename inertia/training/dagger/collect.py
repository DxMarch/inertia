"""DAgger data collection: our driver drives in the public sim, the privileged expert labels.

    uv run python -m inertia.training.dagger.collect OUT_DIR --weights <weights dir> \
        --tracks Spielberg Silverstone Spa --rollouts 24 --lat 7 --brake 8 [--every 2]

Per rollout: random start progress, lateral offset and yaw; the mode cycles through
clean driver | driver plus steering-noise bursts | driver with random expert takeovers.
Executed actions are the driver's (or noisy / expert), labels are always the expert's at the
visited state. Writes OUT_DIR/<track>_<i>.npz with frames (N, 120, 160, 3) uint8, labels,
measured speed and curvature, plus OUT_DIR/summary.json.
"""

import argparse
import json
import zlib
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from simulation.grand_prix.race import TrackGeometry

from inertia.training.dagger.driver import load_driver
from inertia.training.dagger.rollout import rollout, track_assets

MODES = ("clean", "noise", "takeover")


def curvature_at(geometry: TrackGeometry, s: float, ds: float = 1.0) -> float:
    """Unsigned curvature (1/m) of the centreline around arclength s."""
    pts = np.array([geometry.point_at(s + d, 0.0)[:2] for d in (-ds, 0.0, ds)])
    h = np.arctan2(*np.diff(pts, axis=0).T[::-1])
    return float(abs(np.angle(np.exp(1j * (h[1] - h[0])))) / ds)


def worker(job: tuple[str, int, dict[str, Any]]) -> dict[str, Any]:
    """One rollout; `args` holds out, weights, lat, brake, cutoff and every."""
    track, idx, args = job
    rng = np.random.default_rng(1000 * (zlib.crc32(track.encode()) % 1000) + idx)
    driver = load_driver(Path(args["weights"]).resolve())
    _, geometry, _, _ = track_assets(track)
    mode = MODES[idx % 3]
    start_s = float(rng.uniform(0, geometry.length_m))
    right, left = geometry.width_at(start_s)
    lateral = float(rng.uniform(-0.6 * right, 0.6 * left))
    yaw = float(rng.uniform(-0.25, 0.25))
    summary, rec = rollout(
        track,
        driver=driver.drive,
        seed=int(rng.integers(1 << 30)),
        start_s=start_s,
        start_lateral=lateral,
        start_yaw=yaw,
        cutoff_s=args["cutoff"],
        record=True,
        rng=rng,
        expert_kwargs={"lateral_accel": args["lat"], "braking": args["brake"], "max_speed": 8.0},
        noise_prob=0.02 if mode == "noise" else 0.0,
        noise_std=0.12,
        expert_prob=0.02 if mode == "takeover" else 0.0,
    )
    assert rec is not None
    keep = np.arange(0, len(rec["frame"]), args["every"])
    if len(keep) == 0:
        return {**summary, "mode": mode, "n": 0}
    curv = np.array([curvature_at(geometry, rec["progress"][i]) for i in keep], np.float32)
    np.savez_compressed(
        Path(args["out"]) / f"{track}_{idx:03d}.npz",
        frames=rec["frame"][keep],
        steer=rec["expert_steer"][keep].astype(np.float32),
        speed=rec["expert_speed"][keep].astype(np.float32),
        meas_speed=rec["speed"][keep].astype(np.float32),
        curvature=curv,
        source=rec["source"][keep].astype(np.int8),
        exec_steer=rec["exec_steer"][keep].astype(np.float32),
        track=np.array(track),
        mode=np.array(mode),
        start_lateral=np.array(lateral),
    )
    return {**summary, "mode": mode, "n": len(keep)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tracks", nargs="+", default=["Spielberg", "Silverstone", "Spa"])
    ap.add_argument("--rollouts", type=int, default=24, help="per track")
    ap.add_argument("--lat", type=float, default=7.0, help="expert lateral acceleration, m/s^2")
    ap.add_argument("--brake", type=float, default=8.0, help="expert braking, m/s^2")
    ap.add_argument("--cutoff", type=float, default=40.0, help="simulated seconds per rollout")
    ap.add_argument("--every", type=int, default=2, help="keep every n-th control tick")
    ap.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    jobs = [(t, i, args) for i in range(a.rollouts) for t in a.tracks]
    with Pool(a.jobs) as pool:
        results = pool.map(worker, jobs, chunksize=1)
    (a.out / "summary.json").write_text(json.dumps(results, indent=1))
    for mode in MODES:
        rs = [r for r in results if r["mode"] == mode]
        crashed = sum(r["reason"] == "collision" for r in rs)
        print(f"{mode:9s} rollouts {len(rs):3d}  frames {sum(r['n'] for r in rs):6d}  collisions {crashed}")
    print("total frames", sum(r["n"] for r in results))


if __name__ == "__main__":
    main()
