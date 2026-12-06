"""Train, inspect, fetch, and benchmark model artifacts."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from simulation.grand_prix.cli import positive_seconds

from inertia.training.benchmark import ReplayEvaluator, rank_models, render
from inertia.training.dataset import Dataset
from inertia.training.factory import train_model
from inertia.training.model_registry import ModelRegistry
from inertia.training.policies import registry
from inertia.training.races import (
    DEFAULT_RACE_LOOK,
    RACE_LOOKS,
    race_jobs,
    render_races,
    require_race_simulator,
    run_registered_race,
)
from inertia.training.solo import lap_jobs, rank_laps, run_registered_lap


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m inertia.training", description=__doc__)
    parser.add_argument("--backend", choices=("local", "modal"), default="local")
    parser.add_argument("--dataset", type=Path, default=Path("data/gp-dataset"), help="local dataset root")
    parser.add_argument("--registry", type=Path, default=Path("data/models"), help="local model registry")
    parser.add_argument(
        "--plugin", action="append", default=[], help="importable module exporting POLICIES; repeatable"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("policy")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--gpu", help="Modal GPU type (e.g. A10G); omit for CPU")
    commands.add_parser("list")
    fetch = commands.add_parser("fetch")
    fetch.add_argument("policy")
    fetch.add_argument("version")
    fetch.add_argument("destination", type=Path)
    benchmark = commands.add_parser("benchmark")
    benchmark.add_argument("--format", choices=("markdown", "csv"), default="markdown")
    benchmark.add_argument("--policy", action="append", help="rank only this policy's artifacts; repeatable")
    benchmark.add_argument("--offline-only", action="store_true", help="skip the public simulator")
    benchmark.add_argument("--cutoff", type=positive_seconds, default=130.0, help="simulated seconds per solo lap")
    benchmark.add_argument("--lap-details", type=Path, help="write per-circuit results to this JSON file")
    benchmark.add_argument("--race-leaderboard", type=Path, help="also run multi-car races and write their leaderboard")
    benchmark.add_argument("--race-details", type=Path, help="write individual multi-car results to this JSON file")
    benchmark.add_argument(
        "--race-look", choices=RACE_LOOKS, help=f"NumPy camera look for multi-car races (default: {DEFAULT_RACE_LOOK})"
    )
    args = parser.parse_args(argv)
    models = ModelRegistry(args.registry)

    if args.command == "train":
        specs = registry(args.plugin)
        if args.policy not in specs:
            parser.error(f"unknown policy {args.policy!r}; choices: {', '.join(sorted(specs))}")
        if args.backend == "modal":
            import modal

            from inertia.training.modal_app import app, train_remote

            with modal.enable_output(), app.run():
                record = train_remote.with_options(gpu=args.gpu).remote(args.policy, args.plugin, args.seed)
        else:
            if args.gpu is not None:
                parser.error("--gpu is for --backend modal; local device selection is up to the trainer")
            record = train_model(specs[args.policy], Dataset.open(args.dataset), models, args.seed)
        print(json.dumps(asdict(record), indent=2))
    elif args.command == "list":
        if args.backend == "modal":
            from inertia.training.modal_app import list_remote

            records = list_remote()
        else:
            records = models.list()
        print(json.dumps([asdict(record) for record in records], indent=2))
    elif args.command == "fetch":
        if args.backend == "modal":
            from inertia.training.modal_app import fetch_remote

            fetch_remote(args.policy, args.version, args.destination)
        else:
            models.fetch(args.policy, args.version, args.destination)
    else:
        if args.offline_only and args.lap_details is not None:
            parser.error("--lap-details requires closed-loop benchmarking")
        if args.race_details is not None and args.race_leaderboard is None:
            parser.error("--race-details requires --race-leaderboard")
        if args.race_look is not None and args.race_leaderboard is None:
            parser.error("--race-look requires --race-leaderboard")
        race_look = args.race_look or DEFAULT_RACE_LOOK
        if args.race_leaderboard is not None:
            if args.offline_only:
                parser.error("--race-leaderboard requires closed-loop benchmarking")
            outputs = [path.resolve() for path in (args.lap_details, args.race_details, args.race_leaderboard) if path]
            if len(outputs) != len(set(outputs)):
                parser.error("benchmark output paths must be distinct")
            try:
                require_race_simulator()
            except ModuleNotFoundError as error:
                parser.error(str(error))
        if args.backend == "modal":
            from inertia.training.modal_app import app, benchmark_remote, lap_remote, race_remote

            with app.run():
                rows, missing = benchmark_remote.remote(args.plugin, args.policy)
                laps = (
                    []
                    if args.offline_only
                    else list(lap_remote.starmap((job, args.plugin, args.cutoff) for job in lap_jobs(rows)))
                )
                races = (
                    []
                    if args.race_leaderboard is None
                    else list(race_remote.starmap((job, args.plugin) for job in race_jobs(rows, race_look)))
                )
        else:
            specs = registry(args.plugin)
            rows, missing = rank_models(
                specs, models, ReplayEvaluator(Dataset.open(args.dataset).test), policies=args.policy
            )
            laps = (
                []
                if args.offline_only
                else [run_registered_lap(job, specs, models, args.cutoff) for job in lap_jobs(rows)]
            )
            races = (
                []
                if args.race_leaderboard is None
                else [run_registered_race(job, specs, models) for job in race_jobs(rows, race_look)]
            )
        if missing:
            print(f"No trained artifact: {', '.join(missing)}", file=sys.stderr)
        if not rows:
            parser.error("no trained artifacts to benchmark; run train first")
        if args.offline_only:
            print(render(rows, args.format), end="")
        else:
            print(render(rank_laps(rows, laps), args.format, score_label="offline_score"), end="", flush=True)
        if args.lap_details is not None:
            args.lap_details.parent.mkdir(parents=True, exist_ok=True)
            args.lap_details.write_text(json.dumps([asdict(lap) for lap in laps], indent=2) + "\n")
        if args.race_leaderboard is not None:
            args.race_leaderboard.parent.mkdir(parents=True, exist_ok=True)
            args.race_leaderboard.write_text(render_races(rows, races, args.format, race_look))
        if args.race_details is not None:
            args.race_details.parent.mkdir(parents=True, exist_ok=True)
            args.race_details.write_text(json.dumps([asdict(race) for race in races], indent=2) + "\n")


if __name__ == "__main__":
    main()
