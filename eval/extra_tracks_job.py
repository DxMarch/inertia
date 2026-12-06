"""Validate extra circuits: geometry stats + one oracle solo run per track in Daniel's race sim, on Modal.

    RACESIM_SRC=<sim worktree with extra-tracks patch> EXTRA=$INERTIA_WORK/extra_tracks \
    inertia/.venv/bin/modal run cloud_job/extra_tracks_job.py [--tracks A,B] [--out file.json]
"""
import json
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
SIM = Path(os.environ.get("RACESIM_SRC", "/nonexistent"))
EXTRA = Path(os.environ.get("EXTRA", "/nonexistent"))
IGNORE = [".venv", ".git", "**/__pycache__", "*.mp4"]

app = modal.App("gp-extra-tracks")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("numpy<2.4", "gymnasium>=0.29.1,<1", "numba>=0.61,<0.66", "opencv-python-headless>=4.9,<5",
                 "pandas>=2,<4", "pillow>=9.1", "PyYAML>=6", "scipy>=1.11", "shapely>=2",
                 "yamldataclassconfig>=1.5,<2", "git+https://github.com/Zakee47/cognition-grand-prix-sim.git")
    .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "RACESIM_EXTRA_TRACKS": "/extra"})
    .add_local_dir(SIM, "/sim", ignore=IGNORE)
    .add_local_dir(EXTRA, "/extra", ignore=["*.patch"])
    .add_local_dir(ROOT / "cloud_job" / "fullinfo", "/fullinfo", ignore=IGNORE)
)

RUNNER = """
import json, sys
sys.path[:0] = ["/sim", "/fullinfo"]
import run_one
spec = json.loads(sys.argv[1])
json.dump(run_one.run(spec), open(sys.argv[2], "w"))
"""


def geometry(track: str) -> dict:
    import numpy as np
    from shapely.geometry import LineString, Polygon
    from inertia.racesim.track import RaceTrack

    rt = RaceTrack.load(track)
    cw = np.asarray(rt.assets.centerline_widths, float)  # x, y, w_right, w_left
    p = cw[:, :2]
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    nrm = np.column_stack((-t[:, 1], t[:, 0])) / np.linalg.norm(t, axis=1, keepdims=True)
    right, left = p - nrm * cw[:, 2:3], p + nrm * cw[:, 3:4]
    simple = LineString(np.vstack([p, p[:1]])).is_simple
    # edges crossing each other => folded track
    edges_ok = LineString(np.vstack([right, right[:1]])).is_simple and LineString(np.vstack([left, left[:1]])).is_simple
    return {"length_m": round(rt.length_m, 2), "min_width_m": round(float((cw[:, 2] + cw[:, 3]).min()), 3),
            "mean_width_m": round(float((cw[:, 2] + cw[:, 3]).mean()), 3),
            "max_curvature": round(float(rt.curvature.max()), 3), "min_radius_m": round(float(1 / rt.curvature.max()), 2),
            "centerline_simple": bool(simple), "edges_simple": bool(edges_ok)}


@app.function(image=image, cpu=2, memory=4096, timeout=1800)
def check(track: str) -> dict:
    import subprocess
    import sys
    sys.path.insert(0, "/sim")
    out = {"track": track}
    try:
        out["geometry"] = geometry(track)
    except Exception as e:  # noqa: BLE001
        out["geometry_error"] = repr(e)
    spec = {"mode": "oracle", "track": track, "laps": 2, "seed": 0, "params": {"lateral_accel": 6.0, "braking": 5.0}}
    p = subprocess.run(["python", "-c", RUNNER, json.dumps(spec), "/tmp/out.json"], cwd="/sim",
                       capture_output=True, text=True)
    if p.returncode != 0:
        out["error"] = (p.stderr or p.stdout)[-1500:]
        return out
    r = json.loads(Path("/tmp/out.json").read_text())
    out["oracle"] = {k: r.get(k) for k in ("finished", "race_time_s", "lap_times_s", "track_limit_strikes",
                                           "wall_strikes", "off_track_s", "mean_speed_mps", "max_speed_mps")}
    return out


@app.local_entrypoint()
def main(tracks: str = "", out: str = "extra_tracks_validation.json"):
    names = tracks.split(",") if tracks else sorted(d.name for d in EXTRA.iterdir() if d.is_dir() and (d / f"{d.name}.yaml").exists()) + [
        "Spielberg", "Silverstone", "Spa", "Zandvoort"]
    res = list(check.map(names, return_exceptions=True))
    res = [r if not isinstance(r, Exception) else {"error": repr(r)} for r in res]
    for r in res:
        print(json.dumps(r)[:500])
    Path(out).write_text(json.dumps(res, indent=1))
