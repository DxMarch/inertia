"""Unattended Modal job: traffic sweep, one DAgger iteration, training and lap evaluation.

    uv run modal deploy inertia/training/train.py                   # once: the training function used below
    uv run modal run --detach inertia/training/offline_job.py [--smoke] [--learner d0-all --it-name iter1 ...]

The orchestrator is itself a remote function, so the laptop can go offline. It reads models from
/data/v1/runs/<name>/ on the `inertia-dataset` volume and writes /data/offline_job/<stamp>/:
  report.md, report.json   summary and all raw results (lap rows work with `tracking log-laps`)
  candidate/               recommended inertia.weights.npz + driver_config.json (uploaded nowhere)
Fetch later: uv run modal volume get inertia-dataset offline_job/<stamp> runs/offline_job/
"""

import json
import time
from pathlib import Path
from typing import Any

import modal

REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")  # the container mounts it at /repo
SIM = "git+https://github.com/Zakee47/cognition-grand-prix-sim@e91c1b4f0de0121402864c60c7b5cb87870888aa"
app = modal.App("gp-offline-job")
vol = modal.Volume.from_name("inertia-dataset")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("numpy<2.4", SIM)
    .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": "/repo"})
    .add_local_dir(REPO / "inertia", "/repo/inertia", ignore=["__pycache__"])
    .add_local_file(REPO / "driver.py", "/repo/driver.py")
)
TRACKS = ["Spielberg", "Silverstone", "Spa", "Zandvoort"]
BASE_CFG: dict[str, Any] = {
    "speed_cap": 8.0,
    "lost_speed": 1.5,
    "steer_ema": 0.8,
    "steer_rate": 0.25,
    "speed_gain": 1.0,
    "traffic": True,
}
TRAFFIC_CFGS: dict[str, dict[str, float]] = {
    "follow": {},
    "follow_h0.3": {"traffic_headway_s": 0.3},
    "follow_h0.6": {"traffic_headway_s": 0.6},
    "ot0.05": {"overtake_bias": 0.05},
    "ot0.1": {"overtake_bias": 0.1},
    "ot0.15": {"overtake_bias": 0.15},
}


def _weights(model: str, cfg: dict[str, Any]) -> str:
    """A local weights dir with the model's checkpoint and BASE_CFG + cfg as driver_config.json."""
    import hashlib
    import shutil

    key = hashlib.sha1(json.dumps([model, cfg], sort_keys=True).encode()).hexdigest()[:10]
    out = Path(f"/tmp/w_{model}_{key}")
    if not out.exists():
        out.mkdir(parents=True)
        shutil.copy(f"/data/v1/runs/{model}/inertia.weights.npz", out)
        (out / "driver_config.json").write_text(json.dumps({**BASE_CFG, **cfg}))
    return str(out)


@app.function(image=image, volumes={"/data": vol}, cpu=1, memory=2048, timeout=900, retries=1)
def race_job(job: tuple[Any, ...]) -> dict[str, Any]:
    from inertia.training.race_harness import race

    track, scenario, opp_speed, name, cfg, model, seconds, seed = job
    try:
        out = race((track, scenario, opp_speed, name, cfg, _weights(model, cfg), seconds, seed))
    except Exception as exc:  # keep the sweep going
        out = {"track": track, "scenario": scenario, "opp_speed": opp_speed, "config": name, "seed": seed}
        out["error"] = repr(exc)[-500:]
    out["model"] = model
    return out


@app.function(image=image, volumes={"/data": vol}, cpu=1, memory=4096, timeout=900, retries=1)
def collect_job(job: tuple[str, int, dict[str, Any]]) -> dict[str, Any]:
    from inertia.training.dagger import collect

    track, idx, args = job
    args = {**args, "weights": _weights(args["model"], {"traffic": False})}
    Path(args["out"]).mkdir(parents=True, exist_ok=True)
    try:
        res = collect.worker((track, idx, args))
    except Exception as exc:
        res = {"track": track, "idx": idx, "error": repr(exc)[-500:], "n": 0}
    vol.commit()
    return res


@app.function(image=image, volumes={"/data": vol}, cpu=1, memory=2048, timeout=900, retries=1)
def lap_job(job: tuple[str, dict[str, Any], str, int]) -> dict[str, Any]:
    from simulation.grand_prix.time_trial import TimeTrialConfig, run_lap

    from inertia.training.dagger.driver import load_driver

    model, cfg, track, seed = job
    try:
        driver = load_driver(Path(_weights(model, cfg)))
        res = run_lap(driver.drive, TimeTrialConfig(map_name=track, seed=seed), cutoff_s=130.0)
    except Exception as exc:
        res = {"track": track, "valid": False, "reason": "error", "error": repr(exc)[-500:]}
    res.update(seed=seed, model=model)
    return res


def _traffic_summary(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for r in results:
        s = rows.setdefault(
            (r.get("model", ""), r["config"]),
            {"races": 0, "car": 0, "wall": 0, "errors": 0, "passes": 0, "progress": 0.0},
        )
        s["races"] += 1
        if "error" in r:
            s["errors"] += 1
            continue
        s["car"] += r["collision"] == "car"
        s["wall"] += r["collision"] == "wall"
        s["passes"] += r["passes"]
        s["progress"] += r["ego_progress_m"]
    for s in rows.values():
        ok = s["races"] - s["errors"]
        s["mean_progress_m"] = round(s.pop("progress") / ok, 1) if ok else None
    return {f"{m}|{c}": v for (m, c), v in rows.items()}


def _lap_summary(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = {}
    for model in sorted({r["model"] for r in results}):
        rs = [r for r in results if r["model"] == model]
        valid = [r for r in rs if r.get("valid")]
        per: dict[str, float | None] = {}
        for t in TRACKS:
            times = [r["lap_time_s"] for r in valid if r["track"] == t]
            per[t] = round(sum(times) / len(times), 2) if times else None
        total = round(sum(v for v in per.values() if v is not None), 2) if all(per.values()) else None
        out[model] = {"valid": f"{len(valid)}/{len(rs)}", "per_track": per, "sum": total}
    return out


def _best_model(report: dict[str, Any]) -> str:
    """Fastest model by summed mean lap time among those with every lap valid; else the learner."""
    laps = report.get("laps") or {}
    ok = {m: v for m, v in laps.items() if v["sum"] is not None and len(set(v["valid"].split("/"))) == 1}
    return min(ok, key=lambda m: ok[m]["sum"]) if ok else str(report["learner"])


def _best_traffic(report: dict[str, Any]) -> tuple[str, dict[str, float]]:
    """Traffic config with the most progress and no contact on the learner; 'follow' unless >3% better."""
    prefix = f"{report['learner']}|"
    summ = {k.removeprefix(prefix): v for k, v in (report.get("traffic") or {}).items() if k.startswith(prefix)}
    safe = {n: v for n, v in summ.items() if v["car"] == 0 and v["wall"] == 0 and v["errors"] == 0}
    if not safe:
        return "follow", {}
    name = max(safe, key=lambda n: safe[n]["mean_progress_m"] or 0)
    follow = (safe.get("follow") or {}).get("mean_progress_m") or 0
    if name != "follow" and "follow" in safe and (safe[name]["mean_progress_m"] or 0) < 1.03 * follow:
        name = "follow"
    return name, TRAFFIC_CFGS.get(name, {})


def _markdown(report: dict[str, Any]) -> str:
    lines = [f"# Offline job {report['stamp']}", "", "## Stages", ""]
    lines += [f"- {k}: {v}" for k, v in report["stages"].items()]
    lines += ["", f"## Traffic sweep ({report['learner']})", ""]
    lines += ["| model|config | races | car contact | wall | errors | passes | mean progress m |", "|---" * 7 + "|"]
    for k, v in (report.get("traffic") or {}).items():
        cells = [k, *(v[c] for c in ("races", "car", "wall", "errors", "passes", "mean_progress_m"))]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines += ["", "## Laps (solo, traffic layer on)", ""]
    lines += ["| model | valid | " + " | ".join(TRACKS) + " | sum |", "|---" * (len(TRACKS) + 3) + "|"]
    for m, v in (report.get("laps") or {}).items():
        per = " | ".join(str(v["per_track"][t]) for t in TRACKS)
        lines.append(f"| {m} | {v['valid']} | {per} | {v['sum']} |")
    if report.get("traffic_new"):
        lines += ["", "## Traffic check, new model (follow)", ""]
        lines += [f"- {k}: {v}" for k, v in report["traffic_new"].items()]
    lines += ["", "## DAgger collection", "", f"{report.get('dagger_collect')}", ""]
    lines += ["## Recommendation", "", f"{report.get('recommendation')}", ""]
    return "\n".join(lines)


@app.function(image=image, volumes={"/data": vol}, cpu=2, memory=4096, timeout=4 * 3600)
def orchestrate(
    smoke: bool = False,
    learner: str = "d0-all",
    it_name: str = "iter1",
    prev: str = "iter0",
    prefix: str = "d1",
    lat: float = 9.0,
    brake: float = 10.0,
    traffic_sweep: bool = True,
) -> str:
    import shutil

    stamp = time.strftime("%Y%m%d-%H%M%S") + ("-smoke" if smoke else "")
    root = Path("/data/offline_job") / stamp
    root.mkdir(parents=True, exist_ok=True)
    args = {"learner": learner, "it_name": it_name, "prev": prev, "prefix": prefix, "lat": lat, "brake": brake}
    report: dict[str, Any] = {"stamp": stamp, "smoke": smoke, "stages": {}, "learner": learner, "args": args}

    def save() -> None:
        (root / "report.json").write_text(json.dumps(report, indent=1, default=str))
        vol.commit()

    def stage(name: str, fn: Any) -> None:
        t0 = time.time()
        try:
            fn()
            report["stages"][name] = {"ok": True, "minutes": round((time.time() - t0) / 60, 1)}
        except Exception as exc:
            report["stages"][name] = {"ok": False, "error": repr(exc)[-1000:]}
        save()

    tracks = TRACKS[:1] if smoke else TRACKS
    seeds = [0] if smoke else [0, 1, 2]
    seconds = 15.0 if smoke else 40.0
    scenarios = ["one_ahead"] if smoke else ["one_ahead", "grid", "train", "stopped"]

    # 1. Traffic sweep on the learner.
    def traffic() -> None:
        cfgs = {"follow": {}, "ot0.1": {"overtake_bias": 0.1}} if smoke else TRAFFIC_CFGS
        speeds = [3.0] if smoke else [3.0, 4.5, 6.0]
        jobs = [
            (t, sc, v, n, c, learner, seconds, s)
            for t in tracks
            for sc in scenarios
            for v in speeds
            for n, c in cfgs.items()
            for s in seeds
        ]
        res = list(race_job.map(jobs, order_outputs=False))
        report["traffic_raw"] = res
        report["traffic"] = _traffic_summary(res)

    if traffic_sweep:
        stage("traffic_sweep", traffic)

    # 2. DAgger iteration: the learner drives, a faster expert labels (all 4 tracks).
    it = f"{it_name}-smoke" if smoke else it_name

    def dagger_collect() -> None:
        cfg = {"out": f"/data/dagger/{it}", "model": learner, "lat": lat, "brake": brake}
        cfg.update(cutoff=10.0 if smoke else 40.0, every=2)
        jobs = [(t, i, cfg) for i in range(1 if smoke else 36) for t in tracks]
        res = list(collect_job.map(jobs, order_outputs=False))
        report["dagger_collect"] = {
            "rollouts": len(res),
            "frames": sum(r.get("n", 0) for r in res),
            "collisions": sum(r.get("reason") == "collision" for r in res),
            "errors": [r["error"] for r in res if "error" in r][:5],
        }

    stage("dagger_collect", dagger_collect)

    # 3. Train held-out and all-track models (deployed gp-train app).
    trained: list[str] = []

    def train() -> None:
        fn = modal.Function.from_name("gp-train", "train")
        calls = {}
        for name, all_tracks in ((f"{prefix}-heldout", False), (f"{prefix}-all", True)):
            run = f"{name}-smoke" if smoke else name
            calls[run] = fn.spawn(
                run,
                1 if smoke else 25,
                False,
                "demo_vision_lap",
                all_tracks=all_tracks,
                dagger=f"{prev},{it}",
                dagger_share=0.5,
                use_teacher="dagger_oracle",
            )
        for run, call in calls.items():
            call.get()
            trained.append(run)
        vol.reload()

    stage("train", train)

    # 4. Solo laps: learner vs the new models.
    def laps() -> None:
        jobs: list[tuple[str, dict[str, Any], str, int]] = [
            (m, {}, t, s) for m in [learner, *trained] for t in tracks for s in seeds
        ]
        res = list(lap_job.map(jobs, order_outputs=False))
        report["laps_raw"] = res
        report["laps"] = _lap_summary(res)

    stage("laps", laps)

    # 5. Traffic check on the best new model with the default follow layer.
    def traffic_new() -> None:
        best = _best_model(report)
        if best == learner:
            return
        speeds = [3.0] if smoke else [3.0, 4.5]
        jobs: list[tuple[Any, ...]] = [
            (t, sc, v, "follow", {}, best, seconds, s)
            for t in tracks
            for sc in scenarios
            for v in speeds
            for s in seeds[:2]
        ]
        res = list(race_job.map(jobs, order_outputs=False))
        report["traffic_new_raw"] = res
        report["traffic_new"] = _traffic_summary(res)

    stage("traffic_new_model", traffic_new)

    # 6. Recommendation and candidate folder.
    def recommend() -> None:
        best = _best_model(report)
        tcfg_name, tcfg = _best_traffic(report)
        if best != learner and not all(v["car"] == 0 for v in report.get("traffic_new", {}).values()):
            best = learner
        cand = root / "candidate"
        cand.mkdir(exist_ok=True)
        shutil.copy(f"/data/v1/runs/{best}/inertia.weights.npz", cand)
        (cand / "driver_config.json").write_text(json.dumps({**BASE_CFG, **tcfg}))
        report["recommendation"] = {"model": best, "traffic_config": tcfg_name, "driver_config": {**BASE_CFG, **tcfg}}

    stage("recommend", recommend)
    (root / "report.md").write_text(_markdown(report))
    save()
    print("done", root)
    return str(root)


@app.local_entrypoint()
def main(
    smoke: bool = False,
    learner: str = "d0-all",
    it_name: str = "iter1",
    prev: str = "iter0",
    prefix: str = "d1",
    lat: float = 9.0,
    brake: float = 10.0,
    traffic_sweep: bool = True,
) -> None:
    call = orchestrate.spawn(smoke, learner, it_name, prev, prefix, lat, brake, traffic_sweep)
    print("spawned orchestrator", call.object_id, "(smoke)" if smoke else "")
    if smoke:
        print(call.get())
