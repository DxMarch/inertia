"""adaptive-gain: race fixed vs adaptive speed gain in the bench race sim on Modal (strict track-limit margin option).

SIM = scratch copy of bench_runs/racesim with race.py patched: `outside = excess > -RACESIM_LIMIT_MARGIN` (metres).
    INERTIA_WORK=... ADAPT_SIM=<sim copy> ADAPT_CODE=<inertia worktree> ADAPT_WEIGHTS=<weights dir> \
      inertia/.venv/bin/modal run cloud_job/adaptive_job.py --variants fixed95,adapt --margins 0,0.3 --seeds 0,1 --out file.json
Variants are overrides on driver_config.json (VARIANTS below).
"""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("INERTIA_WORK", ROOT))
SIM = Path(os.environ.get("ADAPT_SIM", "/nonexistent"))  # only needed locally, to build the image
CODE = Path(os.environ.get("ADAPT_CODE", "/nonexistent"))
WEIGHTS = Path(os.environ.get("ADAPT_WEIGHTS", "/nonexistent"))
EXTRA = WORK / "extra_tracks"
PUBLIC = ["Spielberg", "Silverstone", "Spa", "Zandvoort"]
HELDOUT = json.loads((EXTRA / "split.json").read_text())["heldout"] if (EXTRA / "split.json").is_file() else []
GP_SIM = "git+https://github.com/Zakee47/cognition-grand-prix-sim.git@e91c1b4f0de0121402864c60c7b5cb87870888aa"
IGNORE = [".venv", ".git", "**/__pycache__", "*.mp4", ".pytest_cache", ".ruff_cache"]
VARIANTS = {
    "fixed95": {"speed_gain": 0.95},
    "fixed105": {"speed_gain": 1.05},
    "adapt": {"speed_gain": 0.95, "adaptive_gain": 1, "gain_max": 1.15},
    "adapt_hi": {"speed_gain": 0.95, "adaptive_gain": 1, "gain_max": 1.25, "gain_step": 0.03},
}

app = modal.App("gp-adaptive")
image = (
    modal.Image.debian_slim(python_version="3.12").apt_install("git")
    .pip_install("numpy<2.4", "gymnasium>=0.29.1,<1", "numba>=0.61,<0.66", "opencv-python-headless>=4.9,<5",
                 "pandas>=2,<4", "pillow>=9.1", "PyYAML>=6", "scipy>=1.11", "shapely>=2",
                 "yamldataclassconfig>=1.5,<2", GP_SIM)
    .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "RACESIM_EXTRA_TRACKS": "/extra"})
    .add_local_dir(EXTRA, "/extra", ignore=["*.patch"])
    .add_local_dir(SIM, "/sim", ignore=IGNORE)
    .add_local_dir(CODE, "/code", ignore=IGNORE)
    .add_local_dir(WEIGHTS, "/weights")
    .add_local_dir(ROOT / "cloud_job" / "bench", "/bench", ignore=IGNORE)
)


@app.function(image=image, cpu=2, memory=4096, timeout=3000, retries=0)
def race(spec: dict) -> dict:
    w = Path(tempfile.mkdtemp()) / "w"
    shutil.copytree("/weights", w)
    cfg = {**json.loads((w / "driver_config.json").read_text()), **spec["overrides"]}
    (w / "driver_config.json").write_text(json.dumps(cfg))
    full = {"mode": "policy", "suite": "race", "track": spec["track"], "seed": spec["seed"], "difficulty": "hard",
            "code": "/code", "weights": str(w)}
    p = subprocess.run(["python", "/bench/run_one.py", json.dumps(full), "/tmp/out.json"], cwd="/sim",
                       capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": "/sim:/bench", "RACESIM_LIMIT_MARGIN": str(spec["margin"])})
    if p.returncode or not Path("/tmp/out.json").is_file():
        return {"spec": spec, "error": (p.stderr or p.stdout)[-3000:]}
    out = json.loads(Path("/tmp/out.json").read_text())
    out["spec"] = spec
    return out


@app.local_entrypoint()
def main(variants: str = "fixed95,adapt", margins: str = "0,0.3", seeds: str = "0,1", tracks: str = "all",
         out: str = "", smoke: bool = False):
    tl = PUBLIC + HELDOUT if tracks == "all" else tracks.split(",")
    if smoke:
        tl = tl[:1]
    specs = [{"variant": v, "overrides": VARIANTS[v], "margin": float(m), "track": t, "seed": int(s)}
             for v in variants.split(",") for m in margins.split(",") for s in seeds.split(",") for t in tl]
    results = []
    for r in race.map(specs, order_outputs=False, return_exceptions=True):
        r = r if isinstance(r, dict) else {"error": repr(r)}
        results.append(r)
        s = r.get("spec", {})
        print(s.get("variant"), s.get("margin"), s.get("track"), s.get("seed"),
              {k: r.get(k) for k in ("finished", "race_time_s", "strikes", "track_limit_strikes", "black_flag", "retired", "dnf")} if "error" not in r else "ERROR " + r["error"][-300:], flush=True)
        if out:
            Path(out).write_text(json.dumps(results))
