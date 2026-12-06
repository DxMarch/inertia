"""MLflow experiment tracking: one run per driver configuration, keyed by a `run_key` tag.

The store is `$INERTIA_WORK/mlflow/mlflow.db` (default `runs/mlflow/`, see `inertia/training/paths.py`).
Training writes `report.json`; `import-train` logs it, and lap evaluations (`run_laps.py`) are
logged onto the same run.

    uv run python -m inertia.training.tracking import-train <run dir with report.json>
    uv run mlflow ui --backend-store-uri sqlite:///<work dir>/mlflow/mlflow.db
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402

from inertia.training.paths import REPO, WORK  # noqa: E402

TRACKING_URI = f"sqlite:///{WORK / 'mlflow' / 'mlflow.db'}"
ARTIFACTS = (WORK / "mlflow" / "artifacts").as_uri()
EXPERIMENT = "inertia-driver"


def setup() -> None:
    (WORK / "mlflow" / "artifacts").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACTS)
    mlflow.set_experiment(EXPERIMENT)


def run_for(run_key: str, **tags: str) -> Any:
    """Start (or resume) the run tagged run_key."""
    setup()
    found = mlflow.search_runs(filter_string=f"tags.run_key = '{run_key}'", output_format="list")
    if found:
        return mlflow.start_run(run_id=found[0].info.run_id)
    return mlflow.start_run(run_name=run_key, tags={"run_key": run_key, **tags})


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_train(run_dir: Path) -> None:
    """Log a training run directory (report.json, weights, driver_config.json) to MLflow."""
    report = json.loads((run_dir / "report.json").read_text())
    meta, history = report["meta"], report["history"]
    with run_for(meta["run"], kind="learned", model_format=meta["format"]):
        mlflow.log_params(
            {
                k: (json.dumps(v) if isinstance(v, list | dict) else v)
                for k, v in meta.items()
                if k not in ("format", "run")
            }
        )
        train_py = REPO / "inertia" / "training" / "train.py"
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
            for name, value in zip(("loss_steer", "loss_speed", "loss_curv"), row["loss"], strict=True):
                mlflow.log_metric(name, value, step=step)
            mlflow.log_metric("trainval_steer_mae", row["train_val"]["steer_mae_own"], step=step)
            for segment, res in row["test"].items():
                prefix = f"zandvoort/{segment}"
                mlflow.log_metric(f"{prefix}/steer_mae", res["steer_mae_own"], step=step)
                mlflow.log_metric(f"{prefix}/steer_corr", res["steer_corr_own"], step=step)
                mlflow.log_metric(f"{prefix}/speed_mae", res["speed_mae_own"], step=step)
            if row.get("dagger_val"):
                mlflow.log_metric("dagger_val/steer_mae", row["dagger_val"]["steer_mae_own"], step=step)
                mlflow.log_metric("dagger_val/speed_mae", row["dagger_val"]["speed_mae_own"], step=step)
        print("imported", meta["run"], "epochs", len(history))


def log_laps(
    run_key: str, results: list[dict[str, Any]], *, source_sha: str, weights_dir: str | None, kind: str
) -> None:
    """Log gp-sim JSON lap summaries (each with an extra 'seed') onto the run tagged run_key."""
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
            means = [
                sum(r["lap_time_s"] for r in results if r["track"] == t) / sum(r["track"] == t for r in results)
                for t in tracks
            ]
            mlflow.log_metric("lap/time_sum_mean", sum(means))
        mlflow.log_dict({"laps": results}, f"laps/laps_{len(results)}.json")


def main() -> None:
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
    else:
        results = json.loads(args.json.read_text())
        log_laps(args.run_key, results, source_sha=args.source_sha, weights_dir=None, kind=args.kind)


if __name__ == "__main__":
    main()
