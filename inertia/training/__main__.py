"""Train, inspect, fetch, and benchmark model artifacts."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from inertia.training.benchmark import ReplayEvaluator, rank_models, render
from inertia.training.dataset import Dataset
from inertia.training.factory import train_model
from inertia.training.model_registry import ModelRegistry
from inertia.training.policies import registry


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
        if args.backend == "modal":
            from inertia.training.modal_app import app, benchmark_remote

            with app.run():
                rows, missing = benchmark_remote.remote(args.plugin)
        else:
            rows, missing = rank_models(registry(args.plugin), models, ReplayEvaluator(Dataset.open(args.dataset).test))
        if missing:
            print(f"No trained artifact: {', '.join(missing)}", file=sys.stderr)
        if not rows:
            parser.error("no trained artifacts to benchmark; run train first")
        print(render(rows, args.format), end="")


if __name__ == "__main__":
    main()
