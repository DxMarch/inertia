"""Race our driver alone with tyres, pit stops, race rules and the server-style camera.

    uv run python -m inertia.racesim --track spielberg --policy . [--weights-dir DIR] [--laps 3]
        [--qualifying-laps 1] [--video race.mp4] [--chase-video chase.mp4] [--deadline-ms 0] [--renderer godot]

Prints a JSON summary. `--video` writes our onboard frames at 20 fps;
`--chase-video` films our car with the replay's chase cam (needs Godot). Opponents live on the
race-bots branch.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

from inertia.racesim.base.circuits import EVENT_TRACKS, track_name
from inertia.racesim.camera import CAR_COLOURS
from inertia.racesim.godot_camera import GodotCamera
from inertia.racesim.policies import load_policy
from inertia.racesim.race import QUALIFYING_DEADLINE_MS, RaceConfig, run_race
from inertia.racesim.track import RaceTrack


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--track", required=True, type=str.title, choices=EVENT_TRACKS)
    parser.add_argument("--policy", type=Path, default=Path("."), help="policy source directory")
    parser.add_argument("--entry-point", default="driver:Drive")
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--laps", type=int, default=3)
    parser.add_argument("--qualifying-laps", type=int, default=0, help="solo timed laps per car to set the grid")
    parser.add_argument("--qualifying-deadline-ms", type=float, default=QUALIFYING_DEADLINE_MS, help="0 = off")
    parser.add_argument("--pit-window", type=int, nargs=2, default=None, help="first and last lap (default 2..laps-1)")
    parser.add_argument("--wear-scale", type=float, default=None, help="tyre wear multiplier (default 10 / laps)")
    parser.add_argument("--deadline-ms", type=float, default=0.0, help="retire on the first slower action (0 = off)")
    parser.add_argument("--max-strikes", type=int, default=5, help="strikes before a black flag")
    parser.add_argument(
        "--track-limit-penalty-threshold", type=int, default=3, help="breaches before a penalty (0 = off)"
    )
    parser.add_argument("--track-limit-penalty-s", type=float, default=5.0, help="time penalty added to classification")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--renderer", choices=("numpy", "godot"), default="numpy", help="godot needs Godot 4 (INERTIA_GODOT)"
    )
    parser.add_argument("--fixed-look", action="store_true", help="default colours instead of a random look")
    parser.add_argument("--video", type=Path, help="write the onboard camera to this .mp4")
    parser.add_argument("--chase-video", type=Path, help="write the broadcast chase cam (Godot) to this .mp4")
    args = parser.parse_args(argv)
    if args.video and args.chase_video and args.video.resolve() == args.chase_video.resolve():
        parser.error("--video and --chase-video need different files")
    if args.qualifying_laps < 0 or args.qualifying_deadline_ms < 0:
        parser.error("qualifying laps and deadline must be nonnegative")
    if args.track_limit_penalty_threshold < 0 or args.track_limit_penalty_s < 0:
        parser.error("track limit penalty threshold and time must be nonnegative")

    def owner_factory():
        return load_policy(args.policy, args.entry_point, args.weights_dir)

    owner = owner_factory()

    default_window = (max(1, min(2, args.laps - 1)), max(1, args.laps - 1))
    config = RaceConfig(
        track=track_name(args.track),
        laps=args.laps,
        seed=args.seed,
        pit_window=tuple(args.pit_window) if args.pit_window else default_window,
        deadline_ms=args.deadline_ms,
        max_strikes=args.max_strikes,
        random_look=not args.fixed_look,
        renderer=args.renderer,
        wear_scale=args.wear_scale if args.wear_scale is not None else 10.0 / args.laps,
        qualifying_laps=args.qualifying_laps,
        qualifying_deadline_ms=args.qualifying_deadline_ms,
        track_limit_penalty_threshold=args.track_limit_penalty_threshold,
        track_limit_penalty_s=args.track_limit_penalty_s,
    )
    chase: GodotCamera | None = None
    chase_writer = None
    if args.chase_video:
        chase = GodotCamera.chase(RaceTrack.load(config.track), CAR_COLOURS[0], seed=config.seed)
        size = (chase.width, chase.height)
        chase_writer = cv2.VideoWriter(str(args.chase_video), cv2.VideoWriter.fourcc(*"mp4v"), 20, size)
        if not chase_writer.isOpened():
            chase.close()
            parser.error(f"cannot write {args.chase_video}")

    writer = None
    if args.video:
        writer = cv2.VideoWriter(str(args.video), cv2.VideoWriter.fourcc(*"mp4v"), 20, (320, 240))

    def record(tick, frame, observation, action) -> None:
        if writer is not None:
            writer.write(frame[:, :, ::-1])

    def film(tick, car, pose) -> None:
        if chase is not None and chase_writer is not None:
            x, y, yaw = map(float, pose)
            chase_writer.write(chase.render(x, y, yaw)[:, :, ::-1])

    try:
        result = run_race(owner, config, qualifying_driver_factory=owner_factory, on_frame=record, on_tick=film)
    finally:
        if writer is not None:
            writer.release()
        if chase_writer is not None:
            chase_writer.release()
        if chase is not None:
            chase.close()
    print(json.dumps(result, sort_keys=True))
    return 0 if result["finished"] and result["scores"] else 1


if __name__ == "__main__":
    sys.exit(main())
