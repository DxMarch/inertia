"""Run local gp-sim laps (tracks x seeds, in parallel) and log them to MLflow.

    uv run python -m inertia.training.run_laps --run-key d1-all --weights <weights dir> \
        [--source <repo>] [--entry-point module:attribute] [--seeds 0 1 2] [--tracks Spielberg Spa] [--no-log]

`gp-sim` comes from $GP_SIM, PATH (the dev group installs it), or $INERTIA_WORK/simenv/bin/gp-sim.
Only committed code is tested (`git archive HEAD` of --source), and every lap runs single-threaded
with no environment variables or network (`env -i`, `unshare -Urn`), like the official worker.
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from inertia.perception.learned import CHECKPOINT as PERCEPTION_CHECKPOINT
from inertia.policy.cnn import CHECKPOINT as CNN_CHECKPOINT
from inertia.policy.cnn_driver import CONFIG_FILE
from inertia.training.paths import REPO, TRACKS, WORK

CNN_ENTRY_POINT = "inertia.policy.cnn_driver:Driver"
SUBMISSION_ENTRY_POINT = "driver:Drive"


def gp_sim() -> Path:
    found = os.environ.get("GP_SIM") or shutil.which("gp-sim") or WORK / "simenv" / "bin" / "gp-sim"
    return Path(found).expanduser().resolve()


def lap_entry_point(source: Path, weights: Path | None, override: str | None) -> str:
    if override is not None:
        return override
    if (
        weights is not None
        and (weights / CNN_CHECKPOINT).is_file()
        and not (weights / "policy.txt").exists()
        and not (weights / PERCEPTION_CHECKPOINT).is_file()
        and (source / "inertia/policy/cnn_driver.py").is_file()
    ):
        return CNN_ENTRY_POINT
    return SUBMISSION_ENTRY_POINT


def lap_weights(weights: Path | None, entry_point: str, destination: Path) -> Path | None:
    if weights is None or entry_point != CNN_ENTRY_POINT:
        return weights
    destination.mkdir()
    shutil.copyfile(weights / CNN_CHECKPOINT, destination / CNN_CHECKPOINT)
    config_path = weights / CONFIG_FILE
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    config["practice_probe"] = False
    (destination / CONFIG_FILE).write_text(json.dumps(config))
    return destination


def lap(
    source: Path, weights: Path | None, track: str, seed: int, cutoff: float | None, entry_point: str
) -> dict[str, Any]:
    cmd = ["env", "-i", "PATH=/usr/bin:/bin", "CUDA_VISIBLE_DEVICES=", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1"]
    cmd += ["unshare", "-Urn", str(gp_sim()), "lap", "--track", track, "--seed", str(seed), "--policy", str(source)]
    cmd += ["--entry-point", entry_point]
    if weights:
        cmd += ["--weights-dir", str(weights)]
    if cutoff:
        cmd += ["--cutoff", str(cutoff)]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=source)
    lines = [line for line in proc.stdout.strip().splitlines() if line.startswith("{")]
    if not lines:
        error = (proc.stderr or proc.stdout)[-2000:]
        return {"track": track, "seed": seed, "valid": False, "reason": "crash", "error": error}
    return {**json.loads(lines[-1]), "seed": seed}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-key", required=True, help="MLflow run_key tag (e.g. d1-all)")
    ap.add_argument("--source", type=Path, default=REPO)
    ap.add_argument("--entry-point", help="override the entry point inferred from the source and weights")
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--tracks", nargs="+", default=TRACKS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--cutoff", type=float)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--kind", default="learned")
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    sha = subprocess.check_output(["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True).strip()
    weights = args.weights.resolve() if args.weights else None
    with tempfile.TemporaryDirectory(prefix="laps-") as tmp:
        source = Path(tmp) / "source"
        source.mkdir()
        archive = subprocess.run(["git", "-C", str(args.source), "archive", "HEAD"], capture_output=True, check=True)
        subprocess.run(["tar", "-xf", "-", "-C", str(source)], input=archive.stdout, check=True)
        entry_point = lap_entry_point(source, weights, args.entry_point)
        staged_weights = lap_weights(weights, entry_point, Path(tmp) / "weights")
        jobs = [(t, s) for s in args.seeds for t in args.tracks]
        with ThreadPoolExecutor(args.jobs) as pool:
            results = list(pool.map(lambda j: lap(source, staged_weights, j[0], j[1], args.cutoff, entry_point), jobs))
    for r in sorted(results, key=lambda r: (r["track"], r["seed"])):
        error = f"  ERR {r['error'][-300:]}" if "error" in r else ""
        print(
            f"{r['track']:12s} seed {r['seed']}  {r.get('reason'):10s} lap {r.get('lap_time_s')}  "
            f"excursions {r.get('track_limit_excursions')}{error}"
        )
    if not args.no_log:
        from inertia.training.tracking import log_laps

        log_laps(args.run_key, results, source_sha=sha, weights_dir=str(weights) if weights else None, kind=args.kind)
        print("logged to MLflow run", args.run_key, "source", sha[:10])


if __name__ == "__main__":
    main()
