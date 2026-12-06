"""Race our driver in Daniel's race simulator (branch devin/...-race-simulator) on Modal, one container per race.

    inertia/.venv/bin/modal run cloud_job/racesim_job.py [--laps 3] [--opponents 3] [--seeds 0] \
        [--tracks Spielberg,Silverstone,Spa,Zandvoort] [--extra "--keep-retired"]

Sources are uploaded from local worktrees: SIM (the simulator branch) and POLICY (our driver, casimir/main),
weights from WEIGHTS. Prints one summary line per race and writes all JSON to OUT.
"""
import json
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
SIM = Path(os.environ.get("RACESIM_SRC", ROOT / "inertia-racesim"))
POLICY = Path(os.environ.get("RACESIM_POLICY", ROOT / ".claude/worktrees/strange-almeida-025607/inertia"))
WEIGHTS = Path(os.environ.get("RACESIM_WEIGHTS", ROOT / "weights_stage_gp2_g07"))
IGNORE = [".venv", ".git", "**/__pycache__", "*.mp4"]

app = modal.App("gp-racesim")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    # gp-sim provides `simulation.*`, which our driver imports (the real worker provides it too)
    .pip_install("numpy<2.4", "gymnasium>=0.29.1,<1", "numba>=0.61,<0.66", "opencv-python-headless>=4.9,<5",
                 "pandas>=2,<4", "pillow>=9.1", "PyYAML>=6", "scipy>=1.11", "shapely>=2",
                 "yamldataclassconfig>=1.5,<2", "git+https://github.com/Zakee47/cognition-grand-prix-sim.git")
    .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    .add_local_dir(SIM, "/sim", ignore=IGNORE)
    .add_local_dir(POLICY, "/policy", ignore=IGNORE)
    .add_local_dir(WEIGHTS, "/weights")
)


@app.function(image=image, cpu=2, memory=4096, timeout=1800)
def race(track: str, laps: int, opponents: int, seed: int, extra: str, cfg: str = "", retire: str = "") -> dict:
    import shutil
    import subprocess

    wdir = "/weights"
    if cfg:  # per-race driver_config.json overrides, e.g. '{"traffic_min_speed": 0.5}'
        import tempfile; wd = tempfile.mkdtemp(); shutil.copytree("/weights", wd, dirs_exist_ok=True)
        c = json.loads(Path(wd + "/driver_config.json").read_text())
        c.update(json.loads(cfg))
        Path(wd + "/driver_config.json").write_text(json.dumps(c))
        wdir = wd

    cmd = ["python", "-m", "inertia.racesim", "--track", track, "--policy", "/policy", "--weights-dir", wdir,
           "--laps", str(laps), "--opponents", str(opponents), "--grid-slot", str(opponents), "--seed", str(seed),
           *extra.split()]
    p = subprocess.run(cmd, cwd="/sim", capture_output=True, text=True, env={**os.environ, "RS_RETIRE": retire})
    try:
        start = p.stdout.index("{")
        out = json.loads(p.stdout[start:])
    except ValueError:
        out = {"error": (p.stderr or p.stdout)[-3000:]}
    return {"track": track, "seed": seed, "cfg": cfg, "retire": retire, "exit": p.returncode, **out}


@app.local_entrypoint()
def main(laps: int = 3, opponents: int = 3, seeds: str = "0", tracks: str = "Spielberg,Silverstone,Spa,Zandvoort",
         extra: str = "", out: str = "", cfgs: str = "", retire: str = ""):
    cfg_list = json.loads(Path(cfgs).read_text()) if cfgs else [{}]
    jobs = [(t, laps, opponents, int(s), extra, json.dumps(c) if c else "", retire)
            for c in cfg_list for s in seeds.split(",") for t in tracks.split(",")]
    results = list(race.starmap(jobs))
    for r in results:
        keys = {k: v for k, v in r.items() if not isinstance(v, (dict, list)) and k != "error"}
        print(json.dumps(keys)[:600], ("ERROR " + r["error"][-600:]) if "error" in r else "")
    if out:
        Path(out).write_text(json.dumps(results, indent=1))
        print("wrote", out)
