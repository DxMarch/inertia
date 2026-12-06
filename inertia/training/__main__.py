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
from inertia.training.race_benchmark import race_jobs, rank_races, run_registered_race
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
    train.add_argument("--resume-actor", type=Path, help="local residual PPO actor checkpoint")
    train.add_argument("--learned-base", type=Path, help="PR #17 checkpoint file for learned-residual-ppo")
    commands.add_parser("list")
    fetch = commands.add_parser("fetch")
    fetch.add_argument("policy")
    fetch.add_argument("version")
    fetch.add_argument("destination", type=Path)
    benchmark = commands.add_parser("benchmark")
    benchmark.add_argument("--format", choices=("markdown", "csv"), default="markdown")
    benchmark.add_argument("--policy", action="append", help="rank only this policy's artifacts; repeatable")
    mode = benchmark.add_mutually_exclusive_group()
    mode.add_argument("--offline-only", action="store_true", help="skip simulator evaluation")
    mode.add_argument("--race", action="store_true", help="run three-lap races against three medium opponents")
    benchmark.add_argument("--cutoff", type=positive_seconds, help="simulated seconds per solo lap or race")
    benchmark.add_argument("--lap-details", type=Path, help="write per-circuit results to this JSON file")
    args = parser.parse_args(argv)
    models = ModelRegistry(args.registry)

    if args.command == "train":
        specs = registry(args.plugin)
        if args.policy not in specs:
            parser.error(f"unknown policy {args.policy!r}; choices: {', '.join(sorted(specs))}")
        if args.resume_actor is not None and args.policy != "garage-residual-ppo":
            parser.error("--resume-actor is only supported by garage-residual-ppo")
        if args.learned_base is not None and args.policy != "learned-residual-ppo":
            parser.error("--learned-base is only supported by learned-residual-ppo")
        if args.backend == "local" and args.policy == "learned-residual-ppo" and args.learned_base is None:
            parser.error("local learned-residual-ppo training requires --learned-base")
        if args.backend == "modal":
            import modal

            from inertia.training.modal_app import app, train_remote

            with modal.enable_output(), app.run():
                resume_actor = args.resume_actor.read_bytes() if args.resume_actor is not None else None
                learned_base = args.learned_base.read_bytes() if args.learned_base is not None else None
                record = train_remote.with_options(gpu=args.gpu).remote(
                    args.policy, args.plugin, args.seed, resume_actor, learned_base
                )
        else:
            if args.gpu is not None:
                parser.error("--gpu is for --backend modal; local device selection is up to the trainer")
            record = train_model(
                specs[args.policy],
                Dataset.open(args.dataset),
                models,
                args.seed,
                resume_actor=args.resume_actor,
                learned_base=args.learned_base,
            )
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
        cutoff = args.cutoff if args.cutoff is not None else 240.0 if args.race else 130.0
        if args.backend == "modal":
            from inertia.training.modal_app import app, benchmark_remote, lap_remote, race_remote

            with app.run():
                rows, missing = benchmark_remote.remote(args.plugin, args.policy)
                races = (
                    list(race_remote.starmap((job, args.plugin, cutoff) for job in race_jobs(rows)))
                    if args.race
                    else []
                )
                laps = (
                    list(lap_remote.starmap((job, args.plugin, cutoff) for job in lap_jobs(rows)))
                    if not args.offline_only and not args.race
                    else []
                )
        else:
            specs = registry(args.plugin)
            rows, missing = rank_models(
                specs, models, ReplayEvaluator(Dataset.open(args.dataset).test), policies=args.policy
            )
            races = [run_registered_race(job, specs, models, cutoff) for job in race_jobs(rows)] if args.race else []
            laps = (
                [run_registered_lap(job, specs, models, cutoff) for job in lap_jobs(rows)]
                if not args.offline_only and not args.race
                else []
            )
        if missing:
            print(f"No trained artifact: {', '.join(missing)}", file=sys.stderr)
        if not rows:
            parser.error("no trained artifacts to benchmark; run train first")
        if races:
            sim = races[0].summary
            print(f"Race simulator: {sim['simulator_tag']} ({sim['simulator_commit']})", file=sys.stderr)
        if args.offline_only:
            print(render(rows, args.format), end="")
        else:
            ranked = rank_races(rows, races) if args.race else rank_laps(rows, laps)
            print(render(ranked, args.format, score_label="offline_score"), end="", flush=True)
        if args.lap_details is not None:
            args.lap_details.parent.mkdir(parents=True, exist_ok=True)
            details = [asdict(race) for race in races] if args.race else [asdict(lap) for lap in laps]
            args.lap_details.write_text(json.dumps(details, indent=2) + "\n")


if __name__ == "__main__":
    main()
