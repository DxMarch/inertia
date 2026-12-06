"""Race our driver locally against map-aware opponents with the Godot-style camera.

    uv run python -m inertia.racesim --track spielberg --policy . [--weights-dir DIR] [--laps 3]
        [--opponents 3] [--grid-slot 3] [--video race.mp4] [--deadline-ms 50]

Prints a JSON summary. `--video` writes the onboard frames at 20 fps.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
from simulation.grand_prix.circuits import EVENT_TRACKS, track_name
from simulation.grand_prix.cli import load_driver

from inertia.racesim.race import RaceConfig, run_race


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--track", required=True, type=str.title, choices=EVENT_TRACKS)
    parser.add_argument("--policy", type=Path, default=Path("."), help="policy source directory")
    parser.add_argument("--entry-point", default="driver:Drive")
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--laps", type=int, default=3)
    parser.add_argument("--opponents", type=int, default=3)
    parser.add_argument("--grid-slot", type=int, default=3)
    parser.add_argument("--opponent-speeds", type=float, nargs="+", default=[4.6, 4.8, 5.0])
    parser.add_argument("--pit-window", type=int, nargs=2, default=None, help="first and last lap (default 2..laps-1)")
    parser.add_argument("--wear-scale", type=float, default=None, help="tyre wear multiplier (default 10 / laps)")
    parser.add_argument("--deadline-ms", type=float, default=50.0, help="0 disables the action deadline")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fixed-look", action="store_true", help="default colours instead of a random look")
    parser.add_argument("--video", type=Path, help="write the onboard camera to this .mp4")
    args = parser.parse_args(argv)
    driver = load_driver(
        args.policy.resolve(), args.entry_point, args.weights_dir.resolve() if args.weights_dir else None
    )
    owner = getattr(driver, "__self__", driver)  # load_driver returns the bound drive method
    config = RaceConfig(
        track=track_name(args.track),
        laps=args.laps,
        opponents=args.opponents,
        grid_slot=args.grid_slot,
        seed=args.seed,
        opponent_speeds=tuple(args.opponent_speeds),
        pit_window=tuple(args.pit_window) if args.pit_window else (min(2, args.laps), max(1, args.laps - 1)),
        deadline_ms=args.deadline_ms,
        random_look=not args.fixed_look,
        wear_scale=args.wear_scale if args.wear_scale is not None else 10.0 / args.laps,
    )
    writer = None
    if args.video:
        writer = cv2.VideoWriter(str(args.video), cv2.VideoWriter.fourcc(*"mp4v"), 20, (320, 240))

    def record(tick, frame, observation, action) -> None:
        if writer is not None:
            writer.write(frame[:, :, ::-1])

    try:
        result = run_race(owner, config, on_frame=record)
    finally:
        if writer is not None:
            writer.release()
    print(json.dumps(result, sort_keys=True))
    return 0 if result["finished"] and result["scores"] else 1


if __name__ == "__main__":
    sys.exit(main())
