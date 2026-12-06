"""Race-like benchmark that ranks candidate drivers, on Modal (one container per race).

    INERTIA_WORK=$INERTIA_WORK inertia/.venv/bin/modal run cloud_job/bench.py \
        [--only name1,name2] [--suites pace,race] [--tracks ...] [--seeds 0,1] [--smoke] [--dry-run]

Candidates: notes/experiments/bench_candidates.json (append entries; see "fields" there). A candidate is
(name, code ref of DxMarch/inertia OR a local code dir, weights dir, driver_config.json overrides).

Per candidate x 4 tracks x 2 seeds:
  pace : solo 3-lap run, mean flying lap (laps 2-3), gap % to the full-information oracle
  race : 10 laps vs 3 scripted bots ("hard"), start last, mandatory stop + 2 compounds, 5-strike black flag
Clean = every race finished, scored, not retired, and every pace run finished. Clean candidates rank above the rest,
by total adjusted race time (8 races). Results are cached per (candidate hash, suite, track, seed) under
$INERTIA_WORK/bench_runs/results/<hash>/, so re-runs only race new or changed candidates.

Simulator: DxMarch/inertia devin/1796533325-race-simulator @ 2b40a40 + cloud_job/bench/racesim-bots.patch
(local merge of devin/1796536992-race-bots: opponents, contact, standing start; keeps 2b40a40's tyre wear fit;
wall hits counted separately). Built once into $INERTIA_WORK/bench_runs/racesim.
"""
import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import modal

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("INERTIA_WORK", ROOT))
INERTIA_REPO = Path(os.environ.get("BENCH_INERTIA_REPO", WORK / "inertia"))  # main clone of DxMarch/inertia
SIM_BASE = "ae19f082e63f5e971e25252cf905062f5fe9a036"
SIM_PATCH = ROOT / "cloud_job" / "bench" / "racesim-bots.patch"
SIM = Path(os.environ.get("BENCH_SIM", WORK / "bench_runs" / "racesim"))
RUNS = WORK / "bench_runs"
CANDIDATES = ROOT / "notes" / "experiments" / "bench_candidates.json"
LEADERBOARD = ROOT / "notes" / "experiments" / "LEADERBOARD.md"
TRACKS = ["Spielberg", "Silverstone", "Spa", "Zandvoort"]
EXTRA = Path(os.environ.get("BENCH_EXTRA_TRACKS", WORK / "extra_tracks"))  # from the extra-tracks worker
HIDDEN = json.loads((EXTRA / "split.json").read_text())["heldout"] if (EXTRA / "split.json").is_file() else []
GP_SIM = "git+https://github.com/Zakee47/cognition-grand-prix-sim.git@e91c1b4f0de0121402864c60c7b5cb87870888aa"
SEEDS = [0, 1]
DIFFICULTY = "hard"
ORACLE = {"lateral_accel": 22.0, "braking": 12.0, "edge_margin_m": 0.2}
IGNORE = [".venv", ".git", "**/__pycache__", "*.mp4", ".pytest_cache", ".ruff_cache"]
WEIGHT_FILES = ("driver_config.json",)  # plus every *.npz / *.json the driver may read, see _stage_weights
VOLUME = "gp-data"
VOL_ROOT = "bench/cand"


def _sh(*cmd, cwd=None, **kw) -> str:
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True, **kw).stdout.strip()


def ensure_sim() -> str:
    """Build the merged simulator checkout once; return its identity (base + patch hash)."""
    patch_hash = hashlib.sha256(SIM_PATCH.read_bytes()).hexdigest()[:12]
    stamp = SIM / ".bench_sim"
    ident = f"{SIM_BASE[:7]}+{patch_hash}"
    if not (stamp.is_file() and stamp.read_text() == ident):
        if SIM.exists():
            _sh("git", "-C", str(INERTIA_REPO), "worktree", "remove", "--force", str(SIM))
        SIM.parent.mkdir(parents=True, exist_ok=True)
        _sh("git", "-C", str(INERTIA_REPO), "worktree", "add", "--detach", str(SIM), SIM_BASE)
        _sh("git", "apply", "--binary", str(SIM_PATCH), cwd=SIM)
        stamp.write_text(ident)
    return ident


# image (needs the sim on disk at import time: build it before modal imports this module remotely)
if modal.is_local():
    ensure_sim()

app = modal.App("gp-bench")
vol = modal.Volume.from_name(VOLUME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("numpy<2.4", "gymnasium>=0.29.1,<1", "numba>=0.61,<0.66", "opencv-python-headless>=4.9,<5",
                 "pandas>=2,<4", "pillow>=9.1", "PyYAML>=6", "scipy>=1.11", "shapely>=2",
                 "yamldataclassconfig>=1.5,<2", GP_SIM)
    .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
          "RACESIM_EXTRA_TRACKS": "/extra"})
    .add_local_dir(EXTRA, "/extra", ignore=["*.patch"])
    .add_local_dir(SIM, "/sim", ignore=IGNORE)
    .add_local_dir(ROOT / "cloud_job" / "bench", "/bench", ignore=IGNORE + ["*.patch"])
)


@app.function(image=image, cpu=2, memory=4096, timeout=3600, volumes={"/vol": vol}, retries=0)
def race(spec: dict) -> dict:
    started = time.time()
    if spec["mode"] == "policy":
        # private copies: a driver may write caches next to its code
        base = Path("/vol") / VOL_ROOT / spec["hash"]
        local = Path("/tmp/cand")
        shutil.rmtree(local, ignore_errors=True)
        shutil.copytree(base / "code", local / "code")
        shutil.copytree(base / "weights", local / "weights")
        spec = {**spec, "code": str(local / "code"), "weights": str(local / "weights")}
    p = subprocess.run(["python", "/bench/run_one.py", json.dumps(spec), "/tmp/out.json"], cwd="/sim",
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "/sim:/bench"})
    if p.returncode != 0 or not Path("/tmp/out.json").is_file():
        return {"spec": spec, "error": (p.stderr or p.stdout)[-4000:], "wall_s": round(time.time() - started, 1)}
    out = json.loads(Path("/tmp/out.json").read_text())
    out["container_wall_s"] = round(time.time() - started, 1)
    return out


# ---------------------------------------------------------------- debugging


@app.function(image=image, cpu=2, memory=4096, timeout=1200, volumes={"/vol": vol})
def debug(spec: dict) -> str:
    base = Path("/vol") / VOL_ROOT / spec["hash"]
    shutil.copytree(base / "code", "/tmp/c/code")
    shutil.copytree(base / "weights", "/tmp/c/weights")
    spec = {**spec, "code": "/tmp/c/code", "weights": "/tmp/c/weights"}
    p = subprocess.run(["python", "/bench/debug_race.py", json.dumps(spec)], cwd="/sim", capture_output=True, text=True,
                       env={"PYTHONPATH": "/sim:/bench", "PATH": "/usr/local/bin:/usr/bin:/bin", "OMP_NUM_THREADS": "1"})
    return p.stdout[-60000:] + "\nSTDERR:" + p.stderr[-3000:]


@app.local_entrypoint()
def dbg(hash: str, track: str = "Spa", seed: int = 1, extra: str = "{}", cutoff: float = 20.0, opponents: int = 3,
        grid_slot: int = 3):
    out = debug.remote({"hash": hash, "track": track, "seed": seed, "extra": json.loads(extra), "cutoff_s": cutoff,
                        "opponents": opponents, "grid_slot": grid_slot})
    print(out)


@app.function(image=image, cpu=2, memory=4096, timeout=3600, volumes={"/vol": vol})
def analyze_one(spec: dict) -> dict:
    base = Path("/vol") / VOL_ROOT / spec["hash"]
    shutil.rmtree("/tmp/c", ignore_errors=True)
    shutil.copytree(base / "code", "/tmp/c/code")
    shutil.copytree(base / "weights", "/tmp/c/weights")
    spec = {**spec, "code": "/tmp/c/code", "weights": "/tmp/c/weights"}
    p = subprocess.run(["python", "/bench/analyze_race.py", json.dumps(spec)], cwd="/sim", capture_output=True,
                       text=True, env={**os.environ, "PYTHONPATH": "/sim:/bench"})
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("BENCHJSON")), None)
    return json.loads(line[9:]) if line else {"spec": spec, "error": (p.stderr or p.stdout)[-3000:]}


@app.local_entrypoint()
def analyze(cases: str, out: str = ""):
    """cases = JSON list of {"hash", "name", "track", "seed", "difficulty"}; writes bench_runs/analysis/<out>.json"""
    specs = json.loads(Path(cases).read_text()) if Path(cases).is_file() else json.loads(cases)
    results = list(analyze_one.map(specs, return_exceptions=True, order_outputs=True))
    dest = RUNS / "analysis" / f"{out or 'analysis'}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps([r if isinstance(r, dict) else {"error": repr(r)} for r in results], indent=1))
    print("wrote", dest)


# ---------------------------------------------------------------- candidates


def _tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(root)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def _stage_code(cand: dict, dest: Path) -> dict:
    """Materialize the candidate's code at dest; return provenance."""
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    if cand.get("code_dir"):  # local (maybe unpushed / dirty) worktree: tracked + untracked-not-ignored files
        src = Path(cand["code_dir"]).expanduser()
        head = _sh("git", "-C", str(src), "rev-parse", "HEAD")
        files = _sh("git", "-C", str(src), "ls-files", "-co", "--exclude-standard", "-z").split("\0")
        for rel in filter(None, files):
            if (src / rel).is_file():
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src / rel, dest / rel)
        dirty = bool(_sh("git", "-C", str(src), "status", "--porcelain"))
        pushed = bool(_sh("git", "-C", str(src), "branch", "-r", "--contains", head)) if not dirty else False
        return {"code_sha": head, "code_source": f"local:{src}", "dirty": dirty, "pushed": pushed}
    ref = cand["code_ref"]
    try:
        sha = _sh("git", "-C", str(INERTIA_REPO), "rev-parse", "--verify", f"{ref}^{{commit}}")
    except subprocess.CalledProcessError:
        _sh("git", "-C", str(INERTIA_REPO), "fetch", "origin")
        sha = _sh("git", "-C", str(INERTIA_REPO), "rev-parse", "--verify", f"{ref}^{{commit}}")
    archive = subprocess.run(["git", "-C", str(INERTIA_REPO), "archive", sha], check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)
    pushed = bool(_sh("git", "-C", str(INERTIA_REPO), "branch", "-r", "--contains", sha))
    return {"code_sha": sha, "code_source": "git", "dirty": False, "pushed": pushed}


def _stage_weights(cand: dict, dest: Path) -> dict:
    """Copy what would be submitted (driver_config.json + *.npz + other small json/txt), apply overrides."""
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    src = Path(cand["weights_dir"]).expanduser()
    if not src.is_absolute():
        src = WORK / src
    for f in sorted(src.iterdir()):
        if f.is_file() and (f.suffix in (".npz", ".json") and f.name != "report.json" and f.name != "reference.npz"):
            shutil.copy2(f, dest / f.name)
    for extra in cand.get("weights_files", []):  # e.g. a .pt the driver needs
        shutil.copy2(src / extra, dest / extra)
    cfg_path = dest / "driver_config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
    if cand.get("overrides"):
        cfg.update(cand["overrides"])
        cfg_path.write_text(json.dumps(cfg))
    npz = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:12] for f in sorted(dest.glob("*.npz"))}
    return {"weights_src": str(src), "driver_config": cfg, "npz_sha256": npz}


def stage(cand: dict, sim_ident: str) -> dict:
    base = RUNS / "staged" / cand["name"]
    info = {**_stage_code(cand, base / "code"), **_stage_weights(cand, base / "weights")}
    suite_ident = json.dumps({"sim": sim_ident, "tracks": TRACKS, "hidden": HIDDEN, "seeds": SEEDS, "difficulty": DIFFICULTY,
                              "runner": hashlib.sha256((ROOT / "cloud_job/bench/run_one.py").read_bytes()).hexdigest()})
    h = hashlib.sha256()
    for part in (_tree_hash(base / "code"), _tree_hash(base / "weights"), suite_ident):
        h.update(part.encode())
    info["hash"] = h.hexdigest()[:16]
    info["dir"] = str(base)
    return info


# ---------------------------------------------------------------- scoring


def _load_results(h: str) -> dict:
    d = RUNS / "results" / h
    return {f.stem: json.loads(f.read_text()) for f in sorted(d.glob("*.json"))} if d.is_dir() else {}


def _solo_ok(v: dict) -> bool:
    """A solo (pace/hidden) run is clean when it finished 3 laps, was not retired, and would not have been
    black-flagged (strikes < 5; the solo suites count strikes without flagging)."""
    return bool(v.get("finished") and not v.get("retired") and v.get("strikes", 99) < 5 and "error" not in v)


def _gap(results: dict, prefix: str, tracks: list[str], oracle: dict) -> tuple[dict, float | None]:
    fly, gaps = {}, []
    for t in tracks:
        laps = [v.get("mean_flying_s") for k, v in results.items() if k.startswith(f"{prefix}_{t}_")]
        laps = [x for x in laps if x]
        if laps:
            fly[t] = round(sum(laps) / len(laps), 2)
            if oracle.get(t):
                gaps.append(fly[t] / oracle[t] - 1)
    return fly, (round(100 * sum(gaps) / len(gaps), 1) if gaps else None), len(gaps)


def _classify_lapped(v: dict) -> dict:
    """The sim closes the race 60 s after the leader (a ~6 m/s bot) finishes. A car still running then (not retired,
    no error) is classified as lapped-but-running: race time extrapolated to the full distance at its own average
    pace, and it scores if it already served a stop on 2 compounds."""
    if "error" in v or v.get("finished") or v.get("retired") or (v.get("laps_completed") or 0) < 0.5 * v.get("laps", 10):
        return v  # stuck / barely moving when the race closed: a failure, not a lapped finisher
    t = v["sim_time_s"] * v["laps"] / v["laps_completed"] + (v.get("penalty_s") or 0)
    scores = v.get("stops", 0) >= 1 and len(set(v.get("compounds_used", []))) >= 2
    return {**v, "finished": True, "scores": scores, "adjusted_race_time_s": round(t, 1), "lapped_extrapolated": True}


def _race_stats(races: dict) -> dict:
    """Clean count, failures, strike causes and comparable race time for one set of race results."""
    st = dict(n=len(races), clean=0, positions=[], strikes=0, contacts=0, walls=0, tl=0, black=0, over50=0,
              fails=[], lapped=0)
    per_track = {}
    for k, v in sorted(races.items()):
        v = _classify_lapped(v)
        st["lapped"] += bool(v.get("lapped_extrapolated"))
        ok = bool(v.get("finished") and v.get("scores") and not v.get("retired"))
        st["clean"] += ok
        if not ok:
            why = v.get("retired") or ("no-score" if v.get("finished") else "error" if "error" in v else "dnf")
            st["fails"].append(f"{k.split('_', 1)[1]}:{why}@{v.get('laps_completed')}")
        if v.get("finished") and v.get("adjusted_race_time_s"):
            per_track.setdefault(k.split("_")[1], []).append(v["adjusted_race_time_s"])
        st["positions"].append(v.get("position"))
        st["strikes"] += v.get("strikes", 0)
        st["contacts"] += v.get("car_contact_strikes", 0)
        st["walls"] += v.get("wall_strikes", 0)
        st["black"] += v.get("retired") == "black_flag"
        st["over50"] += v.get("steps_over_50ms", 0)
    st["tl"] = st["strikes"] - st["contacts"] - st["walls"]
    # comparable across seed counts: per track the mean adjusted time of finished races, summed over the 4 tracks
    st["time"] = (round(sum(sum(x) / len(x) for x in per_track.values()), 1) if len(per_track) == len(TRACKS)
                  else None)
    st["rate"] = round(st["clean"] / max(1, st["n"]), 3)
    pos = [p for p in st["positions"] if p]
    st["mean_pos"] = round(sum(pos) / max(1, len(pos)), 2)
    return st


def summarize(cand: dict, info: dict, res: dict, oracle: dict) -> dict:
    pace = {k: v for k, v in res.items() if k.startswith("pace_")}
    hidden = {k: v for k, v in res.items() if k.startswith("hidden_")}
    hard = _race_stats({k: v for k, v in res.items() if k.startswith("race_")})
    med = _race_stats({k: v for k, v in res.items() if k.startswith("racemed_")})
    s = {"name": cand["name"], "hash": info["hash"], "n_pace": len(pace), "n_hidden": len(hidden),
         "hard": hard, "med": med}
    s["pace_fly"], s["pace_gap_pct"], s["pace_gap_n"] = _gap(pace, "pace", TRACKS, oracle)
    s["hidden_fly"], s["hidden_gap_pct"], s["hidden_gap_n"] = _gap(hidden, "hidden", HIDDEN, oracle)
    s["pace_clean"] = sum(_solo_ok(v) for v in pace.values())
    s["hidden_clean"] = sum(_solo_ok(v) for v in hidden.values())
    s["hidden_strikes"] = sum(v.get("strikes", 0) for v in hidden.values() if "error" not in v)
    s["hidden_walls"] = sum(v.get("wall_strikes", 0) for v in hidden.values() if "error" not in v)
    s["hidden_off_s"] = round(sum(v.get("off_track_s", 0) for v in hidden.values() if "error" not in v), 1)
    s["hidden_failed"] = sorted(k.split("_")[1] for k, v in hidden.items() if not _solo_ok(v))
    s["errors"] = sum(1 for v in res.values() if "error" in v)
    n = len(TRACKS) * len(SEEDS)
    # ranking basis: races against "normal" (medium) bots when run (>= 8 races), else the hard-bot races
    basis = med if med["n"] >= n else hard
    s["basis"] = "normal" if basis is med else "hard"
    s["complete"] = basis["n"] >= n and len(pace) == n and len(hidden) == len(HIDDEN)
    runs = basis["n"] + len(pace) + len(hidden)
    s["clean_rate"] = round((basis["clean"] + s["pace_clean"] + s["hidden_clean"]) / max(1, runs), 3)
    s["race_time"] = basis["time"]
    s["clean"] = (s["complete"] and basis["clean"] == basis["n"] and s["pace_clean"] == n
                  and s["hidden_clean"] == len(HIDDEN) and not s["errors"])
    # kept for MLflow / older readers
    s.update(clean_races=hard["clean"], race_total_s=hard["time"] or 0, race_clean_rate=hard["rate"],
             mean_pos=hard["mean_pos"], strikes=hard["strikes"], contacts=hard["contacts"], wall_hits=hard["walls"],
             black_flags=hard["black"], steps_over_50ms=hard["over50"], race_fails=hard["fails"])
    gain = info["driver_config"].get("speed_gain")
    s["speed_gain"] = gain
    s["real_risk"] = gain is not None and gain >= 1.15
    return s


def rank(summaries: list[dict]) -> list[dict]:
    """Clean rate over all runs (normal-bot races if run, else hard; + pace + hidden) first, then race time."""
    return sorted(summaries, key=lambda s: (not s["complete"], -s["clean_rate"], s["race_time"] or 1e9))


def _submittable(cand: dict, info: dict) -> str:
    code = "pushed" if info.get("pushed") else ("UNPUSHED local worktree" if info["code_source"] != "git"
                                               else "not on any remote")
    w = "on HF" if cand.get("weights_hf") else "needs HF upload"
    return f"code {code}; weights {w}"


def write_leaderboard(ranked, cands, infos, oracle, stamp, note="", replace_latest=False):
    lines = [f"## Round {stamp}", ""]
    if note:
        lines += [note, ""]
    lines += ["| # | candidate | clean rate (basis) | race time s (per-track mean, summed) | **normal bots**: races clean · TL/wall/car strikes · failures | hard bots: races clean · TL/wall/car · failures | pace gap / clean | **hidden-track gap / clean** · strikes/walls/off s | gain | code | weights | submittable |",
              "|" + "---|" * 12]

    def race_cell(st):
        if not st["n"]:
            return "not run"
        f = ", ".join(st["fails"][:3]) + (" …" if len(st["fails"]) > 3 else "")
        lap = f"; {st['lapped']} extrapolated" if st["lapped"] else ""
        return f"{st['clean']}/{st['n']} · {st['tl']}/{st['walls']}/{st['contacts']}" + (f" · {f}" if f else "") + lap

    for i, s in enumerate(ranked, 1):
        c, inf = cands[s["name"]], infos[s["name"]]
        gap = f"{s['pace_gap_pct']:+}%" if s["pace_gap_pct"] is not None else "–"
        hgap = f"{s['hidden_gap_pct']:+}%" if s["hidden_gap_pct"] is not None else "–"
        if s["hidden_gap_pct"] is not None and s["hidden_gap_n"] < len(HIDDEN):
            hgap += f" (over {s['hidden_gap_n']})"
        hcell = f"{hgap} / {s['hidden_clean']}/{s['n_hidden']} · {s['hidden_strikes']}/{s['hidden_walls']}/{s['hidden_off_s']}"
        if s["hidden_failed"]:
            hcell += f" (failed: {', '.join(s['hidden_failed'])})"
        code = inf["code_sha"][:7] + ("*" if inf.get("dirty") else "")
        w = Path(c["weights_dir"]).name + (f" {json.dumps(c['overrides'])}" if c.get("overrides") else "")
        if len(w) > 60:
            w = w[:57] + "…"
        gain = f"{s['speed_gain']}" + (" ⚠ sim-clean, real-risk" if s["real_risk"] else "")
        mark = "**" if s["clean"] else ""
        lines.append(
            f"| {i} | {mark}{s['name']}{mark} | {s['clean_rate']:.0%} ({s['basis']}){' ✔ all clean' if s['clean'] else ''}"
            f"{'' if s['complete'] else ' INCOMPLETE'} | {s['race_time'] or '–'} | {race_cell(s['med'])} | "
            f"{race_cell(s['hard'])} | {gap} / {s['pace_clean']}/{s['n_pace']} | {hcell} | {gain} | {code} | {w} | "
            f"{_submittable(c, inf)} |")
    lines += ["", "Oracle mean flying lap (s): " + ", ".join(f"{t} {oracle.get(t, '–')}" for t in TRACKS + HIDDEN), ""]
    block = "\n".join(lines) + "\n"
    header = (
        "# Bench leaderboard\n\nNewest round on top. Method, settings and caveats: `notes/experiments/bench.md`.\n\n"
        "- A race is clean when it finished and scored (stop + 2 compounds) without retirement (10 laps vs 3 bots, start "
        "last, 5-strike black flag). A pace / hidden run is clean when it finished 3 laps with < 5 strikes.\n"
        "- **Ranking:** clean rate over all runs (races + 8 pace + 10 hidden) first, then race time (per track the mean "
        "adjusted time of finished races, summed over the 4 tracks). Races are the **normal (medium) bot** races when a "
        "candidate has them (basis column), else the hard-bot races. Hard-bot results stay visible: the hard bots side-swipe "
        "us on the start grid in most races and rear-end us mid-race (see bench.md, who-hit-whom).\n"
        "- **Hidden-track gap** (solo 3 laps on 10 held-out TUMFTM circuits, 1 seed) is our best proxy for rounds 5–6.\n"
        "- **⚠ sim-clean, real-risk**: speed_gain ≥ 1.15. The sim can be clean at 1.3, but GP1 was black-flagged for "
        "track limits at gain 1.3 on the real server. The sim's NumPy camera is not the server's.\n"
        "- `*` = dirty local worktree. Race failure codes: `<track>_s<seed>:<reason>@<laps done>`.\n\n")
    old = LEADERBOARD.read_text() if LEADERBOARD.is_file() else ""
    old = old[old.find("## Round"):] if "## Round" in old else ""
    if replace_latest and old:  # re-scored the same round: drop its previous table
        nxt = old.find("## Round", 1)
        old = old[nxt:] if nxt > 0 else ""
    LEADERBOARD.write_text(header + block + "\n" + old)


def log_mlflow(s: dict, cand: dict, info: dict, res: dict):
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    (WORK / "mlflow" / "artifacts").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{WORK / 'mlflow' / 'mlflow.db'}")
    if mlflow.get_experiment_by_name("inertia-driver") is None:
        mlflow.create_experiment("inertia-driver", artifact_location=(WORK / "mlflow" / "artifacts").as_uri())
    mlflow.set_experiment("inertia-driver")
    key = f"bench/{cand['name']}"
    found = mlflow.search_runs(filter_string=f"tags.run_key = '{key}' and tags.bench_hash = '{info['hash']}'",
                               output_format="list")
    ctx = (mlflow.start_run(run_id=found[0].info.run_id) if found else
           mlflow.start_run(run_name=key, tags={"run_key": key, "bench_hash": info["hash"], "kind": "bench",
                                                "code_sha": info["code_sha"], "code_source": info["code_source"]}))
    with ctx:
        if not found:
            mlflow.log_params({"weights_dir": cand["weights_dir"], "overrides": json.dumps(cand.get("overrides", {})),
                               "driver_config": json.dumps(info["driver_config"])[:500],
                               "npz": json.dumps(info["npz_sha256"]), "difficulty": DIFFICULTY})
        m = {"clean": float(s["clean"]), "clean_races": s["clean_races"], "race_total_s": s["race_total_s"],
             "pace_clean": s["pace_clean"], "hidden_clean": s["hidden_clean"], "hidden_walls": s["hidden_walls"],
             "hidden_off_s": s["hidden_off_s"], "clean_rate": s["clean_rate"],
             "med_races": s["med"]["n"], "med_clean": s["med"]["clean"],
             "mean_pos": s["mean_pos"], "strikes": s["strikes"], "contacts": s["contacts"], "wall_hits": s["wall_hits"],
             "black_flags": s["black_flags"], "steps_over_50ms": s["steps_over_50ms"]}
        for key in ("pace_gap_pct", "hidden_gap_pct"):
            if s[key] is not None:
                m[key] = s[key]
        m.update({f"pace_fly_{t}": v for t, v in s["pace_fly"].items()})
        m.update({f"hidden_fly_{t}": v for t, v in s["hidden_fly"].items()})
        for k, v in res.items():
            if k.startswith("race_") and v.get("adjusted_race_time_s"):
                m[f"{k}_time_s"] = v["adjusted_race_time_s"]
        mlflow.log_metrics(m)
        mlflow.log_dict({k: {kk: vv for kk, vv in v.items() if kk != "classification"} for k, v in res.items()},
                        "bench_results.json")
        return mlflow.active_run().info.run_id


# ---------------------------------------------------------------- entrypoint


def merge_sibling_candidates() -> list[str]:
    """Append entries with new names from other worktrees' bench_candidates.json (and the main checkout's)."""
    data = json.loads(CANDIDATES.read_text())
    names = {c["name"] for c in data["candidates"]}
    added = []
    sources = [WORK / "notes/experiments/bench_candidates.json",
               *sorted((WORK / ".claude/worktrees").glob("*/notes/experiments/bench_candidates.json"))]
    for src in sources:
        if not src.is_file() or src.resolve() == CANDIDATES.resolve():
            continue
        try:
            other = json.loads(src.read_text()).get("candidates", [])
        except (json.JSONDecodeError, OSError) as e:
            print(f"cannot read {src}: {e}")
            continue
        for c in other:
            if c.get("name") and c["name"] not in names:
                c = {**c, "note": (c.get("note", "") + f" [merged from {src.parts[-4] if len(src.parts) > 4 else src}]")}
                data["candidates"].append(c)
                names.add(c["name"])
                added.append(c["name"])
    if added:
        CANDIDATES.write_text(json.dumps(data, indent=2) + "\n")
    return added


@app.local_entrypoint()
def main(only: str = "", suites: str = "pace,race,hidden", tracks: str = "", seeds: str = "", smoke: bool = False,
         dry_run: bool = False, note: str = "", merge: bool = True, replace_latest: bool = False,
         score_only: bool = False):
    sim_ident = ensure_sim()
    if merge:
        print("merged candidates:", merge_sibling_candidates())
    cand_list = json.loads(CANDIDATES.read_text())["candidates"]
    if only:
        cand_list = [c for c in cand_list if c["name"] in only.split(",")]
    cands = {c["name"]: c for c in cand_list}
    infos = {}
    for c in cand_list:
        try:
            infos[c["name"]] = stage(c, sim_ident)
        except Exception as e:  # noqa: BLE001  a broken entry must not stop the others
            print(f"SKIP {c['name']}: staging failed: {e}")
    track_list = tracks.split(",") if tracks else TRACKS
    seed_list = [int(s) for s in seeds.split(",")] if seeds else SEEDS

    # oracle (pace suite only, deterministic: seed 0)
    oracle_hash = hashlib.sha256(json.dumps([sim_ident, ORACLE, hashlib.sha256(
        (ROOT / "cloud_job/bench/run_one.py").read_bytes()).hexdigest()]).encode()).hexdigest()[:16]
    specs = []
    if not smoke:
        have = _load_results(f"oracle-{oracle_hash}")
        specs += [{"mode": "oracle", "suite": su, "track": t, "seed": 0, "params": ORACLE,
                   "hash": f"oracle-{oracle_hash}"} for su, tl in (("pace", TRACKS), ("hidden", HIDDEN))
                  for t in tl if f"{su}_{t}_s0" not in have or "error" in have[f"{su}_{t}_s0"]]
    upload = []
    for name, info in infos.items():
        have = _load_results(info["hash"])
        todo = []
        for suite in suites.split(","):
            for t in (HIDDEN if suite == "hidden" else track_list):
                for s in ([0] if suite == "hidden" else seed_list):
                    if smoke:
                        todo.append({"mode": "policy", "suite": "smoke", "track": t, "seed": s, "hash": info["hash"],
                                     "name": name})
                    elif f"{suite}_{t}_s{s}" not in have or "error" in have[f"{suite}_{t}_s{s}"]:
                        # "racemed" = the race suite against normal (medium) bots, stored under its own prefix
                        todo.append({"mode": "policy", "suite": "race" if suite == "racemed" else suite,
                                     "store_as": suite, "track": t, "seed": s, "hash": info["hash"], "name": name,
                                     "difficulty": "medium" if suite == "racemed" else DIFFICULTY})
        if todo:
            upload.append(name)
        specs += todo
    if score_only:
        specs, upload = [], []
    print(f"sim {sim_ident}; {len(infos)} candidates; {len(specs)} races to run; upload {upload}")
    if dry_run:
        for name, info in infos.items():
            print(name, info["hash"], info["code_sha"][:10], info["code_source"], info["driver_config"])
        return
    if upload:
        with vol.batch_upload(force=True) as b:
            for name in upload:
                b.put_directory(infos[name]["dir"] + "/code", f"{VOL_ROOT}/{infos[name]['hash']}/code")
                b.put_directory(infos[name]["dir"] + "/weights", f"{VOL_ROOT}/{infos[name]['hash']}/weights")
    if smoke:  # a 1-lap race with bots per spec, printed only
        for sp in specs:
            sp.update(suite="race", smoke=True)
        for r in race.map(specs, return_exceptions=True, order_outputs=False):
            print(json.dumps({k: v for k, v in r.items() if k not in ("classification", "spec")})[:1500]
                  if isinstance(r, dict) else r)
        return
    t0 = time.time()
    for r in race.map(specs, return_exceptions=True, order_outputs=False):
        if isinstance(r, Exception):
            print("EXCEPTION", repr(r)[:500])
            continue
        sp = r["spec"]
        out = RUNS / "results" / sp["hash"]
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{sp.get('store_as', sp['suite'])}_{sp['track']}_s{sp['seed']}.json").write_text(json.dumps(r))
        brief = {k: r.get(k) for k in ("finished", "scores", "position", "adjusted_race_time_s", "mean_flying_s",
                                       "strikes", "car_contact_strikes", "wall_strikes", "retired", "stops",
                                       "compounds_used", "wall_s")}
        print(f"[{time.time() - t0:6.0f}s] {sp.get('name', 'oracle')} {sp['suite']} {sp['track']} s{sp['seed']}",
              "ERROR " + r["error"][-800:] if "error" in r else json.dumps(brief))

    oracle_res = _load_results(f"oracle-{oracle_hash}")
    oracle = {k.split("_")[1]: v.get("mean_flying_s") for k, v in oracle_res.items() if "error" not in v}
    summaries = []
    for name, info in infos.items():
        res = _load_results(info["hash"])
        if not res:
            continue
        s = summarize(cands[name], info, res, oracle)
        s["mlflow_run"] = log_mlflow(s, cands[name], info, res) if s["complete"] else None
        summaries.append(s)
    ranked = rank(summaries)
    stamp = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M SF")
    write_leaderboard(ranked, cands, infos, oracle, stamp, note, replace_latest)
    (RUNS / "summaries").mkdir(parents=True, exist_ok=True)
    (RUNS / "summaries" / f"{stamp.replace(' ', '_').replace(':', '')}.json").write_text(
        json.dumps({"oracle": oracle, "ranked": ranked, "infos": infos}, indent=1))
    for i, s in enumerate(ranked, 1):
        print(i, s["name"], s["basis"], s["clean_rate"], s["race_time"], "med", f"{s['med']['clean']}/{s['med']['n']}",
              "hard", f"{s['hard']['clean']}/{s['hard']['n']}", s["pace_clean"], s["hidden_clean"], s["pace_gap_pct"],
              s["hidden_gap_pct"], s["med"]["fails"][:3])
    print("wrote", LEADERBOARD)
