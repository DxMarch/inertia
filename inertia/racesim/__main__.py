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

from inertia.racesim.circuits import circuit_name, circuit_names
from inertia.racesim.expert import DIFFICULTIES
from inertia.racesim.policies import load_policy
from inertia.racesim.race import QUALIFYING_DEADLINE_MS, RaceConfig, run_race


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--track", required=True, type=circuit_name, choices=circuit_names())
    parser.add_argument("--policy", type=Path, default=Path("."), help="policy source directory")
    parser.add_argument("--entry-point", default="driver:Drive")
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--laps", type=int, default=3)
    parser.add_argument("--opponents", type=int, default=3)
    parser.add_argument("--grid-slot", type=int, default=3)
    parser.add_argument("--qualifying-laps", type=int, default=0, help="solo timed laps per car to set the grid")
    parser.add_argument("--qualifying-deadline-ms", type=float, default=QUALIFYING_DEADLINE_MS, help="0 = off")
    parser.add_argument("--difficulty", choices=list(DIFFICULTIES), default="medium", help="scripted bots' skill")
    parser.add_argument("--pit-window", type=int, nargs=2, default=None, help="first and last lap (default 2..laps-1)")
    parser.add_argument("--wear-scale", type=float, default=1.0, help="tyre wear multiplier (1 = the server's rate)")
    parser.add_argument("--deadline-ms", type=float, default=0.0, help="race reply limit (0 = off; 50 for GP2)")
    parser.add_argument(
        "--max-strikes", type=int, default=5, help="combined track-limit and wall strikes before a black flag"
    )
    parser.add_argument(
        "--track-limit-penalty-threshold", type=int, default=3, help="breaches before a penalty (0 = off)"
    )
    parser.add_argument("--track-limit-penalty-s", type=float, default=5.0, help="time penalty added to classification")
    parser.add_argument("--contact-penalty-s", type=float, default=5.0, help="time penalty per at-fault contact")
    parser.add_argument("--keep-retired", action="store_true", help="legacy option; retired cars are always cleared")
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
    if args.qualifying_laps < 0 or args.qualifying_deadline_ms < 0:
        parser.error("qualifying laps and deadline must be nonnegative")
    if args.track_limit_penalty_threshold < 0 or args.track_limit_penalty_s < 0:
        parser.error("track limit penalty threshold and time must be nonnegative")

    def owner_factory():
        return load_policy(args.policy, args.entry_point, args.weights_dir)

    owner = owner_factory()
    opponent_factory = None
    if args.opponent_policy:

        def opponent_factory():
            return load_policy(args.opponent_policy, args.opponent_entry_point, args.opponent_weights_dir)

    # Laps 2..laps-1; races under 3 laps keep every lap open, so a stop is always possible.
    default_window = (2, args.laps - 1) if args.laps >= 3 else (1, args.laps)
    config = RaceConfig(
        track=args.track,
        laps=args.laps,
        opponents=args.opponents,
        grid_slot=args.grid_slot,
        seed=args.seed,
        difficulty=args.difficulty,
        pit_window=tuple(args.pit_window) if args.pit_window else default_window,
        deadline_ms=args.deadline_ms,
        max_strikes=args.max_strikes,
        keep_retired=args.keep_retired,
        contact_penalty_s=args.contact_penalty_s,
        random_look=not args.fixed_look,
        renderer=args.renderer,
        wear_scale=args.wear_scale,
        opponent_noise=not args.no_opponent_noise,
        qualifying_laps=args.qualifying_laps,
        qualifying_deadline_ms=args.qualifying_deadline_ms,
        track_limit_penalty_threshold=args.track_limit_penalty_threshold,
        track_limit_penalty_s=args.track_limit_penalty_s,
    )
    writer = None
    if args.video:
        writer = cv2.VideoWriter(str(args.video), cv2.VideoWriter.fourcc(*"mp4v"), 20, (320, 240))

    lights = 0

    def show_start_lights(count: int) -> None:
        nonlocal lights
        lights = count

    def record(tick, frame, observation, action) -> None:
        if writer is not None:
            bgr = frame[:, :, ::-1]
            if lights:
                bgr = bgr.copy()
                left = bgr.shape[1] // 2 - 8 * (config.start_light_count - 1)
                for i in range(config.start_light_count):
                    center = (left + 16 * i, 16)
                    cv2.circle(bgr, center, 7, (15, 15, 15), -1, cv2.LINE_AA)
                    cv2.circle(bgr, center, 5, (35, 35, 255) if i < lights else (55, 55, 55), -1, cv2.LINE_AA)
            writer.write(bgr)

    try:
        result = run_race(
            owner,
            config,
            opponent_factory=opponent_factory,
            qualifying_driver_factory=owner_factory,
            on_frame=record,
            on_start_lights=show_start_lights,
        )
    finally:
        if writer is not None:
            writer.release()
    print(json.dumps(result, sort_keys=True))
    return 0 if result["finished"] and result["scores"] else 1


if __name__ == "__main__":
    sys.exit(main())
