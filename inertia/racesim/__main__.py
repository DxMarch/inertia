"""Race our driver locally against map-aware opponents with the Godot-style camera.

    uv run python -m inertia.racesim --track spielberg --policy . [--weights-dir DIR] [--laps 3]
        [--opponents 3] [--grid-slot 3] [--video race.mp4] [--deadline-ms 0]
        [--opponent-policy DIR [--opponent-entry-point driver:Drive] [--opponent-weights-dir DIR]]

Opponents are noisy scripted cars unless `--opponent-policy` names a driver to race against
(our own, an older checkpoint, or a teacher). Prints a JSON summary. `--video` writes our
onboard frames at 20 fps.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
from simulation.grand_prix.circuits import EVENT_TRACKS, track_name

from inertia.racesim.expert import DIFFICULTIES
from inertia.racesim.policies import load_policy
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
    parser.add_argument("--difficulty", choices=list(DIFFICULTIES), default="medium", help="scripted bots' skill")
    parser.add_argument("--pit-window", type=int, nargs=2, default=None, help="first and last lap (default 2..laps-1)")
    parser.add_argument("--wear-scale", type=float, default=None, help="tyre wear multiplier (default 10 / laps)")
    parser.add_argument("--deadline-ms", type=float, default=0.0, help="retire on the first slower action (0 = off)")
    parser.add_argument("--max-strikes", type=int, default=5, help="strikes before a black flag")
    parser.add_argument("--keep-retired", action="store_true", help="retired cars stay on track as obstacles")
    parser.add_argument("--opponent-policy", type=Path, help="race copies of this driver instead of scripted cars")
    parser.add_argument("--opponent-entry-point", default="driver:Drive")
    parser.add_argument("--opponent-weights-dir", type=Path)
    parser.add_argument("--no-opponent-noise", action="store_true", help="scripted cars drive perfectly")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--renderer", choices=("numpy", "godot"), default="numpy", help="godot needs Godot 4 (INERTIA_GODOT)"
    )
    parser.add_argument("--fixed-look", action="store_true", help="default colours instead of a random look")
    parser.add_argument("--video", type=Path, help="write the onboard camera to this .mp4")
    args = parser.parse_args(argv)
    owner = load_policy(args.policy, args.entry_point, args.weights_dir)
    opponent_factory = None
    if args.opponent_policy:

        def opponent_factory():
            return load_policy(args.opponent_policy, args.opponent_entry_point, args.opponent_weights_dir)

    default_window = (max(1, min(2, args.laps - 1)), max(1, args.laps - 1))
    config = RaceConfig(
        track=track_name(args.track),
        laps=args.laps,
        opponents=args.opponents,
        grid_slot=args.grid_slot,
        seed=args.seed,
        difficulty=args.difficulty,
        pit_window=tuple(args.pit_window) if args.pit_window else default_window,
        deadline_ms=args.deadline_ms,
        max_strikes=args.max_strikes,
        keep_retired=args.keep_retired,
        random_look=not args.fixed_look,
        renderer=args.renderer,
        wear_scale=args.wear_scale if args.wear_scale is not None else 10.0 / args.laps,
        opponent_noise=not args.no_opponent_noise,
    )
    writer = None
    if args.video:
        writer = cv2.VideoWriter(str(args.video), cv2.VideoWriter.fourcc(*"mp4v"), 20, (320, 240))

    def record(tick, frame, observation, action) -> None:
        if writer is not None:
            writer.write(frame[:, :, ::-1])

    try:
        result = run_race(owner, config, opponent_factory=opponent_factory, on_frame=record)
    finally:
        if writer is not None:
            writer.release()
    print(json.dumps(result, sort_keys=True))
    return 0 if result["finished"] and result["scores"] else 1


if __name__ == "__main__":
    sys.exit(main())
