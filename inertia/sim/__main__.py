"""Command line for our simulator (docs/SIMULATOR.md).

uv run python -m inertia.sim godot-install
uv run python -m inertia.sim lap --track spielberg --style dataset
uv run python -m inertia.sim race --track spielberg --laps 4 --video race.mp4
uv run python -m inertia.sim bench --tracks spielberg,spa,random:0-9 --jobs 8
uv run python -m inertia.sim preview --track random:7 --out preview.png
uv run python -m inertia.sim record --tracks random:0-49 --camera cpu --palette random --out data/sim/
"""

import argparse
import importlib
import inspect
import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from inertia.sim import circuits, render
from inertia.sim.lap import LapConfig, Policy, run_lap


def expand_tracks(spec: str) -> list[str]:
    """`spielberg,random:0-3` → spielberg, random:0, random:1, random:2, random:3; `all` = the bundled four."""
    tracks: list[str] = []
    for part in spec.split(","):
        part = part.strip()
        if part == "all":
            tracks += [name.lower() for name in circuits.bundled_names()]
        elif part.startswith(circuits.RANDOM_PREFIX) and "-" in part:
            low, high = part[len(circuits.RANDOM_PREFIX) :].split("-")
            tracks += [f"{circuits.RANDOM_PREFIX}{seed}" for seed in range(int(low), int(high) + 1)]
        elif part:
            tracks.append(part)
    return tracks


def load_policy(directory: Path, entry_point: str, weights: Path | None) -> Policy:
    """As the official runner loads a policy: import, construct if a class, `load`, then `drive`."""
    module_name, _, attribute = entry_point.partition(":")
    sys.path.insert(0, str(directory.resolve()))
    driver = getattr(importlib.import_module(module_name), attribute)
    if inspect.isclass(driver):
        driver = driver()
    load = getattr(driver, "load", None)
    if callable(load):
        load(weights)
    act = getattr(driver, "drive", driver)
    if not callable(act):
        raise TypeError("policy must be callable or have a drive method")
    policy: Policy = act
    return policy


def _lap_job(args: tuple[argparse.Namespace, LapConfig]) -> dict[str, Any]:
    options, config = args
    policy = None if config.teacher_drives else load_policy(options.policy, options.entry_point, options.weights_dir)
    return run_lap(policy, config).summary


def _config(options: argparse.Namespace, track: str) -> LapConfig:
    width, height = (int(v) for v in options.size.split("x"))
    return LapConfig(
        track=track,
        palette=options.palette,
        camera=options.camera,
        style=options.style,
        width=width,
        height=height,
        seed=options.seed,
        cutoff_s=options.cutoff,
        teacher_drives=options.teacher,
    )


def cmd_lap(options: argparse.Namespace) -> int:
    summary = _lap_job((options, _config(options, options.track)))
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["valid"] else 1


def cmd_bench(options: argparse.Namespace) -> int:
    jobs = [(options, _config(options, track)) for track in expand_tracks(options.tracks)]
    with ProcessPoolExecutor(options.jobs) as pool:
        results = list(pool.map(_lap_job, jobs))
    for result in results:
        print(json.dumps(result, sort_keys=True))
    valid = [r for r in results if r["valid"]]
    print(
        f"# {len(valid)}/{len(results)} valid laps; "
        f"mean speed {np.mean([r['mean_speed_mps'] for r in results]):.2f} m/s; "
        f"failures: {sorted({r['reason'] for r in results if not r['valid']}) or 'none'}",
        file=sys.stderr,
    )
    return 0 if len(valid) == len(results) else 1


def cmd_preview(options: argparse.Namespace) -> int:
    import cv2
    from simulation.grand_prix.race import TrackGeometry

    circuit = circuits.load(options.track)
    assets = circuits.to_assets(circuit)
    look = render.palette(options.palette, options.seed * 1_000_003 + zlib.crc32(options.track.encode()))
    texture, origin = render.TextureBuilder(circuit.centerline, assets.runoff).paint(look, options.seed)
    width, height = (int(v) for v in options.size.split("x"))
    camera = render.camera(texture, origin, look, width, height)
    geometry = TrackGeometry(*circuit.centerline.T)
    stations = np.linspace(0, geometry.length_m, 4, endpoint=False)
    if options.camera == "godot":
        from inertia.sim.godot.camera import CameraSpec, GodotCamera

        spec = CameraSpec(width=width, height=height)
        with GodotCamera(
            circuit.centerline, camera_seed=options.seed, style=options.style, runoff=assets.runoff, spec=spec
        ) as godot:
            views = np.hstack(list(godot.render_many([(*geometry.point_at(float(s)), []) for s in stations])))
    else:
        views = np.hstack([camera.render(*geometry.point_at(float(s))) for s in stations])
    scale = views.shape[1] / texture.shape[1]
    top = cv2.resize(
        texture[::-1], (views.shape[1], max(1, int(texture.shape[0] * scale))), interpolation=cv2.INTER_AREA
    )
    image = np.vstack([top, views])
    cv2.imwrite(str(options.out), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    print(json.dumps(circuits.describe(circuit) | {"palette": look.name, "out": str(options.out)}))
    return 0


def _record_job(args: tuple[argparse.Namespace, LapConfig, int]) -> str:
    options, config, episode = args
    result = run_lap(
        None, replace(config, record=True, record_frames=True, teacher_drives=True, steer_noise_rad=options.steer_noise)
    )
    trace = result.trace
    path = options.out / f"{config.track.replace(':', '_')}_{config.seed}.npz"
    # Same field names as the dataset shards (docs/TRAINING.md) where they exist.
    np.savez_compressed(
        path,
        frames=trace["frame"].astype(np.uint8),
        speeds=trace["speed"].astype(np.float32),
        actions=np.c_[trace["teacher_steer"], trace["teacher_speed"]].astype(np.float32),
        curvature_per_m=trace["curvature"].astype(np.float32),
        lateral_m=trace["lateral"].astype(np.float32),
        episode_ids=np.full(len(trace["tick"]), episode, np.int32),
        ticks=trace["tick"].astype(np.int32),
    )
    return f"{path} {len(trace['tick'])} frames {result.summary['reason']}"


def cmd_record(options: argparse.Namespace) -> int:
    options.out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (options, replace(_config(options, track), seed=options.seed + i, teacher_drives=True), i)
        for i, track in enumerate(expand_tracks(options.tracks))
    ]
    with ProcessPoolExecutor(options.jobs) as pool:
        for line in pool.map(_record_job, jobs):
            print(line)
    return 0


def cmd_race(options: argparse.Namespace) -> int:
    from inertia.sim.grand_prix import MechanicsConfig, RaceConfig, run_race

    act = load_policy(options.policy, options.entry_point, options.weights_dir)
    driver = getattr(act, "__self__", None)
    width, height = (int(v) for v in options.size.split("x"))
    end = options.pit_window_end or max(options.pit_window_start, options.laps - 1)
    mechanics = MechanicsConfig(pit_window_start_lap=options.pit_window_start, pit_window_end_lap=end)
    if options.wear_per_m is not None:
        mechanics = replace(mechanics, tyre_wear_per_m=options.wear_per_m)
    config = RaceConfig(
        track=options.track,
        laps=options.laps,
        seed=options.seed,
        camera=options.camera,
        style=options.style,
        camera_width=width,
        camera_height=height,
        mechanics=mechanics,
    )
    video = None
    on_tick = None
    if options.video:
        from simulation.grand_prix.race import TrackGeometry

        from inertia.sim.pit import PitLane
        from inertia.sim.video import RaceVideo

        circuit = circuits.load(options.track)
        lane = PitLane.build(TrackGeometry(*circuit.centerline.T), mechanics.pit_entry_s_m)
        video = RaceVideo(options.video, circuit.centerline, lane, (width, height))
        on_tick = video.add
    try:
        result = run_race(act, config, starting_tyre=getattr(driver, "choose_starting_tyre", None), on_tick=on_tick)
    finally:
        if video is not None:
            video.close()
    summary = dict(result.summary)
    summary.pop("mechanics")
    print(json.dumps(summary))
    return 0 if summary["status"] == "classified" else 1


def cmd_godot_install(options: argparse.Namespace) -> int:
    from inertia.sim.godot import binary

    print(binary.install())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m inertia.sim", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--palette", default="local", help=f"{', '.join(render.PALETTES)} or random")
        sub.add_argument("--size", default="160x120", help="frame size, e.g. 320x240 for the race's")
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument(
            "--camera", choices=("godot", "cpu"), default="godot", help="cpu: fast fallback (docs/SIMULATOR.md)"
        )
        sub.add_argument("--style", choices=("race", "dataset"), default="race", help="Godot look (docs/SIMULATOR.md)")

    def driving(sub: argparse.ArgumentParser) -> None:
        common(sub)
        sub.add_argument("--policy", type=Path, default=Path("."))
        sub.add_argument("--entry-point", default="driver:Drive")
        sub.add_argument("--weights-dir", type=Path)
        sub.add_argument("--cutoff", type=float, default=240.0)
        sub.add_argument("--teacher", action="store_true", help="the map-aware expert drives instead")

    lap = commands.add_parser("lap", help="one lap, JSON summary")
    lap.add_argument("--track", default="spielberg", help="bundled name or random:<seed>")
    driving(lap)
    lap.set_defaults(run=cmd_lap)

    bench = commands.add_parser("bench", help="one lap on each of several circuits, in parallel")
    bench.add_argument("--tracks", default="all,random:0-9")
    bench.add_argument("--jobs", type=int, default=4)
    driving(bench)
    bench.set_defaults(run=cmd_bench)

    preview = commands.add_parser("preview", help="map and four camera views as a PNG")
    preview.add_argument("--track", default="random:0")
    preview.add_argument("--out", type=Path, default=Path("preview.png"))
    common(preview)
    preview.set_defaults(run=cmd_preview)

    record = commands.add_parser("record", help="expert laps saved as dataset-style .npz shards")
    record.add_argument("--tracks", default="random:0-9")
    record.add_argument("--out", type=Path, required=True)
    record.add_argument("--jobs", type=int, default=4)
    record.add_argument("--steer-noise", type=float, default=0.03, help="rad of noise on executed steering")
    driving(record)
    record.set_defaults(run=cmd_record)

    race = commands.add_parser("race", help="a solo race with tyres, pit stops and damage, JSON summary")
    race.add_argument("--track", default="spielberg", help="bundled name or random:<seed>")
    race.add_argument("--laps", type=int, default=10)
    race.add_argument("--pit-window-start", type=int, default=2)
    race.add_argument("--pit-window-end", type=int, help="default: the last lap but one")
    race.add_argument("--wear-per-m", type=float, help="tyre wear per metre (default 0.00022)")
    race.add_argument("--video", type=Path, help="write an MP4 of the onboard view and race data")
    driving(race)
    race.set_defaults(run=cmd_race)

    install = commands.add_parser("godot-install", help="download and verify Godot for --camera godot")
    install.set_defaults(run=cmd_godot_install)

    options = parser.parse_args(argv)
    result: int = options.run(options)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
