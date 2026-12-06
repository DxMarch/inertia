"""Time a driver on a Modal H100 machine while four copies of it race each other.

    RACESIM_POLICY=<policy dir> RACESIM_WEIGHTS=<weights dir> \\
        uv run modal run inertia/racesim/modal_latency.py --track spa --seconds 60

`RACESIM_POLICY` defaults to this repository and `RACESIM_WEIGHTS` to none. Every car's
`drive()` is called at once on each tick (one thread per car), and the summary reports
the latency of each call, so it shows how the driver copes when all cars share one machine.
The race's own runner is private, so treat this as an estimate, not the official limit.
"""

import json
import os
from pathlib import Path

import modal

LOCAL = modal.is_local()
REPO = Path(__file__).resolve().parents[2] if LOCAL else Path("/repo")
POLICY = Path(os.environ.get("RACESIM_POLICY", REPO)).resolve()
WEIGHTS = os.environ.get("RACESIM_WEIGHTS")  # read on the local machine only
SIM = (
    "cognition-grand-prix-sim @ git+https://github.com/Zakee47/cognition-grand-prix-sim"
    "@e91c1b4f0de0121402864c60c7b5cb87870888aa"
)
IGNORE = [".git", ".venv", "data", "weights", "**/__pycache__", "*.mp4"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.6.0", "numpy>=1.26,<3", SIM)
    .env({"PYTHONPATH": "/repo"})
    .add_local_dir(REPO, "/repo", ignore=IGNORE)
    .add_local_dir(POLICY, "/policy", ignore=IGNORE)
)
if WEIGHTS:
    image = image.add_local_dir(Path(WEIGHTS).resolve(), "/weights")
app = modal.App("inertia-racesim-latency", image=image)


@app.function(gpu="H100", cpu=8.0, memory=16384, timeout=3600)
def race(track: str, seconds: float, opponents: int, has_weights: bool) -> dict:
    from inertia.racesim.policies import load_policy
    from inertia.racesim.race import RaceConfig, run_race

    weights = Path("/weights") if has_weights else None

    def make():
        return load_policy(Path("/policy"), "driver:Drive", weights)

    config = RaceConfig(track=track, laps=10, opponents=opponents, cutoff_s=seconds, random_look=False)
    result = run_race(make(), config, opponent_factory=make)
    result["machine"] = {"gpu": "H100", "cpus": os.cpu_count()}
    return result


@app.local_entrypoint()
def main(track: str = "Spielberg", seconds: float = 60.0, opponents: int = 3) -> None:
    print(json.dumps(race.remote(track.title(), seconds, opponents, bool(WEIGHTS)), sort_keys=True))
