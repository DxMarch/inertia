"""MLflow experiment tracking for the inertia driver (local store: $INERTIA_WORK/mlflow, default research/mlflow).

One MLflow run per driver configuration, keyed by a stable `run_key` tag (e.g. "v1-all",
"cv-baseline"). Training on Modal writes report.json; this module imports it, and lap
evaluations (scripts/run_laps.py) are logged onto the same run.

    python research/scripts/tracking.py import-train weights_runs/v1-all
    mlflow ui --backend-store-uri sqlite:///<work dir>/mlflow/mlflow.db   # browse
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402

RESEARCH = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("INERTIA_WORK", RESEARCH))  # holds mlflow/, weights_runs/, ... (not in git)
TRACKING_URI = f"sqlite:///{WORK / 'mlflow' / 'mlflow.db'}"
ARTIFACTS = (WORK / "mlflow" / "artifacts").as_uri()
EXPERIMENT = "inertia-driver"


def setup():
    (WORK / "mlflow" / "artifacts").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACTS)
    mlflow.set_experiment(EXPERIMENT)


def run_for(run_key: str, **tags):
    """Start (or resume) the run tagged run_key."""
    setup()
    found = mlflow.search_runs(filter_string=f"tags.run_key = '{run_key}'", output_format="list")
    if found:
        return mlflow.start_run(run_id=found[0].info.run_id)
    return mlflow.start_run(run_name=run_key, tags={"run_key": run_key, **tags})


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_train(run_dir: Path):
    run_dir = Path(run_dir)
    report = json.loads((run_dir / "report.json").read_text())
    meta, history = report["meta"], report["history"]
    with run_for(meta["run"], kind="learned", model_format=meta["format"]):
        mlflow.log_params({k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                           for k, v in meta.items() if k not in ("format", "run")})
        train_py = RESEARCH / "scripts" / "model_v1" / "train.py"
        if train_py.is_file():
            mlflow.set_tag("train_py_sha256", sha256(train_py)[:16])
            mlflow.log_artifact(str(train_py), "code")
        weights = run_dir / "inertia.weights.npz"
        if weights.is_file():
            mlflow.set_tag("weights_sha256", sha256(weights))
            mlflow.log_artifact(str(weights), "weights")
        if (run_dir / "driver_config.json").is_file():
            mlflow.log_artifact(str(run_dir / "driver_config.json"), "weights")
        mlflow.log_artifact(str(run_dir / "report.json"))
        for row in history:
            step = row["epoch"]
            for name, value in zip(("loss_steer", "loss_speed", "loss_curv"), row["loss"]):
                mlflow.log_metric(name, value, step=step)
            mlflow.log_metric("trainval_steer_mae", row["train_val"]["steer_mae_own"], step=step)
            for segment, res in row["test"].items():
                prefix = f"zandvoort/{segment}"
                mlflow.log_metric(f"{prefix}/steer_mae", res["steer_mae_own"], step=step)
                mlflow.log_metric(f"{prefix}/steer_corr", res["steer_corr_own"], step=step)
                mlflow.log_metric(f"{prefix}/speed_mae", res["speed_mae_own"], step=step)
        print("imported", meta["run"], "epochs", len(history))


def log_laps(run_key: str, results: list[dict], *, source_sha: str, weights_dir: str | None, kind: str):
    """results: gp-sim JSON summaries, each with an extra 'seed'."""
    with run_for(run_key, kind=kind):
        mlflow.set_tag("lap_source_sha", source_sha)
        if weights_dir:
            mlflow.set_tag("lap_weights_dir", weights_dir)
        tracks = sorted({r["track"] for r in results})
        valid_all = []
        for track in tracks:
            rows = [r for r in results if r["track"] == track]
            valid = [r for r in rows if r.get("valid")]
            valid_all += [bool(r.get("valid")) for r in rows]
            mlflow.log_metric(f"lap/{track}/valid_rate", len(valid) / len(rows))
            mlflow.log_metric(f"lap/{track}/excursions", sum(r.get("track_limit_excursions", 0) for r in rows))
            if valid:
                times = [r["lap_time_s"] for r in valid]
                mlflow.log_metric(f"lap/{track}/time_mean", sum(times) / len(times))
                mlflow.log_metric(f"lap/{track}/time_best", min(times))
        mlflow.log_metric("lap/valid_rate", sum(valid_all) / len(valid_all))
        if all(valid_all):
            mlflow.log_metric("lap/time_sum_mean", sum(
                sum(r["lap_time_s"] for r in results if r["track"] == t) / sum(r["track"] == t for r in results)
                for t in tracks))
        mlflow.log_dict({"laps": results}, f"laps/laps_{len(results)}.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("import-train")
    p.add_argument("run_dir", type=Path)
    q = sub.add_parser("log-laps", help="log a JSON list of gp-sim style lap summaries as one run")
    q.add_argument("json", type=Path)
    q.add_argument("--run-key", required=True)
    q.add_argument("--kind", default="oracle")
    q.add_argument("--source-sha", default="n/a")
    args = parser.parse_args()
    if args.cmd == "import-train":
        import_train(args.run_dir)
    elif args.cmd == "log-laps":
        log_laps(args.run_key, json.loads(args.json.read_text()), source_sha=args.source_sha, weights_dir=None,
                 kind=args.kind)


if __name__ == "__main__":
    main()
