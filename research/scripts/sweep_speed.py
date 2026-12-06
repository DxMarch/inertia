"""Sweep speed_gain/speed_cap for a learned checkpoint in the local sim; every config is an MLflow run.

    python research/scripts/sweep_speed.py --base <weights dir> --prefix v1-all \
        --gains 1.0 1.2 1.4 1.6 --cap 8.0 --seeds 0 1

Run keys are "<prefix>-g<gain>-c<cap>". Weights are copied into weights_runs/sweep/<run_key>/.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("INERTIA_WORK", HERE.parent))
PY = sys.executable


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="weights dir with inertia.weights.npz + driver_config.json")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--gains", nargs="+", type=float, required=True)
    ap.add_argument("--cap", type=float, default=8.0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--tracks", nargs="+")
    args = ap.parse_args()

    base_cfg = json.loads((args.base / "driver_config.json").read_text())
    for gain in args.gains:
        key = f"{args.prefix}-g{gain:g}-c{args.cap:g}"
        wdir = ROOT / "weights_runs" / "sweep" / key
        wdir.mkdir(parents=True, exist_ok=True)
        shutil.copy(args.base / "inertia.weights.npz", wdir)
        (wdir / "driver_config.json").write_text(json.dumps({**base_cfg, "speed_gain": gain, "speed_cap": args.cap}))
        cmd = [str(PY), str(HERE / "run_laps.py"), "--run-key", key, "--weights", str(wdir),
               "--seeds", *map(str, args.seeds)]
        if args.tracks:
            cmd += ["--tracks", *args.tracks]
        print("===", key, flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
