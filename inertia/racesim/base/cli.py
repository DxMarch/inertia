"""Run the local simulator with trusted policy code."""

import argparse
import importlib
import inspect
import json
import math
from pathlib import Path
import sys

from .circuits import EVENT_TRACKS, TRACKS_ROOT, track_name


def load_driver(directory: Path, entry_point: str, weights: Path | None):
    module_name, _, attribute = entry_point.partition(":")
    if not module_name or not attribute or ":" in attribute:
        raise ValueError("entry point must be module:attribute")
    sys.path.insert(0, str(directory))
    driver = getattr(importlib.import_module(module_name), attribute)
    if inspect.isclass(driver):
        driver = driver()
    load = getattr(driver, "load", None)
    if callable(load):
        load(weights)
    act = getattr(driver, "drive", driver)
    if not callable(act):
        raise TypeError("policy must be callable or have a drive method")
    return act


def positive_seconds(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return seconds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tracks = commands.add_parser("tracks", help="list bundled circuits")
    tracks.add_argument("--path", action="store_true", help="print the installed map directory")
    lap = commands.add_parser("lap", help="run one local practice lap")
    lap.add_argument("--track", required=True, type=str.title, choices=EVENT_TRACKS)
    lap.add_argument("--policy", required=True, type=Path, help="trusted policy source directory")
    lap.add_argument("--entry-point", default="driver:Drive", help="policy module:attribute")
    lap.add_argument("--weights-dir", type=Path, help="directory of model weights, if needed")
    lap.add_argument("--cutoff", type=positive_seconds, default=240.0, help="simulated seconds before cutoff")
    lap.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "tracks":
        print(TRACKS_ROOT if args.path else "\n".join(EVENT_TRACKS))
        return 0
    if args.seed < 0:
        lap.error("--seed must be nonnegative")
    if not args.policy.is_dir():
        lap.error(f"policy directory does not exist: {args.policy}")
    if args.weights_dir is not None and not args.weights_dir.is_dir():
        lap.error(f"weights directory does not exist: {args.weights_dir}")

    from .time_trial import TimeTrialConfig, run_lap

    try:
        driver = load_driver(args.policy.resolve(), args.entry_point,
                             args.weights_dir.resolve() if args.weights_dir is not None else None)
    except Exception as error:
        lap.error(f"cannot load policy: {error}")
    config = TimeTrialConfig(map_name=track_name(args.track), seed=args.seed, camera_seed=args.seed)
    print(json.dumps(result := run_lap(driver, config, cutoff_s=args.cutoff), sort_keys=True))
    return 0 if result["valid"] else 1
