"""Sweep speed_gain for a checkpoint in the local sim; every config is its own MLflow run.

    uv run python -m inertia.training.sweep_speed --base <weights dir> --prefix d1-all \
        --gains 0.9 1.0 1.2 --cap 8.0 --seeds 0 1

Run keys are "<prefix>-g<gain>-c<cap>". Weights are copied to $INERTIA_WORK/weights_runs/sweep/<run_key>/.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from inertia.training.paths import REPO, WORK
from inertia.training.run_laps import CNN_ENTRY_POINT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="dir with inertia.weights.npz and driver_config.json")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--gains", nargs="+", type=float, required=True)
    ap.add_argument("--cap", type=float, default=8.0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--tracks", nargs="+")
    args = ap.parse_args()

    config = args.base / "driver_config.json"
    base_cfg = json.loads(config.read_text()) if config.is_file() else {}
    for gain in args.gains:
        key = f"{args.prefix}-g{gain:g}-c{args.cap:g}"
        wdir = WORK / "weights_runs" / "sweep" / key
        wdir.mkdir(parents=True, exist_ok=True)
        shutil.copy(args.base / "inertia.weights.npz", wdir)
        (wdir / "driver_config.json").write_text(json.dumps({**base_cfg, "speed_gain": gain, "speed_cap": args.cap}))
        cmd = [
            sys.executable,
            "-m",
            "inertia.training.run_laps",
            "--run-key",
            key,
            "--weights",
            str(wdir),
            "--entry-point",
            CNN_ENTRY_POINT,
        ]
        cmd += ["--seeds", *map(str, args.seeds)]
        if args.tracks:
            cmd += ["--tracks", *args.tracks]
        print("===", key, flush=True)
        subprocess.run(cmd, check=True, cwd=REPO)


if __name__ == "__main__":
    main()
