"""Circuits: the organizers' four bundled ones plus any we add under `data/circuits/`.

Add a circuit from a TUM-format survey (`x_m,y_m,w_tr_right_m,w_tr_left_m` rows at real scale,
like https://github.com/TUMFTM/racetrack-database):

    uv run python -m inertia.racesim.circuits add path/to/Monza.csv [--name Monza]

It scales the survey the way the organizers built their maps (`map-sources/build_maps.py` in
cognition-grand-prix-sim) and writes the map image, its YAML, the centreline and a default
run-off file (`<Name>_runoff.json`, edit it to add sections) to `data/circuits/<Name>/`.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml  # type: ignore[import-untyped]
from f1tenth_gym.envs.track import Track
from f1tenth_gym.envs.track.raceline import Raceline
from PIL import Image, ImageDraw
from simulation.grand_prix.circuits import EVENT_TRACKS
from simulation.grand_prix.runoff import WIDTH_SCALE, RunoffMap
from simulation.grand_prix.time_trial import TrackAssets, load_track_assets

CIRCUITS_DIR = Path(__file__).with_name("data") / "circuits"
# The organizers' map build: survey metres x 0.08, widths x WIDTH_SCALE, a 0.30 m verge, 5 cm pixels.
DISTANCE_SCALE, RESOLUTION, VERGE_M = 0.08, 0.05, 0.30
DEFAULT_RUNOFF = {"default": {"bands_m": {"asphalt": 2, "grass": 10}, "barrier": "armco"}, "sections": []}


def added_circuits() -> tuple[str, ...]:
    if not CIRCUITS_DIR.is_dir():
        return ()
    return tuple(sorted(d.name for d in CIRCUITS_DIR.iterdir() if (d / f"{d.name}.yaml").is_file()))


def circuit_names() -> tuple[str, ...]:
    return (*EVENT_TRACKS, *added_circuits())


def circuit_name(name: str) -> str:
    names = {n.casefold(): n for n in circuit_names()}
    try:
        return names[name.casefold()]
    except KeyError:
        raise ValueError(f"track must be one of {', '.join(circuit_names())}") from None


def load_circuit(name: str) -> TrackAssets:
    name = circuit_name(name)
    if name in EVENT_TRACKS:
        return load_track_assets(name)
    directory = CIRCUITS_DIR / name
    centerline_csv = directory / f"{name}_centerline.csv"
    centerline = np.loadtxt(centerline_csv, delimiter=",")
    track = Track.from_track_path(directory / f"{name}.yaml")
    track.centerline = track.raceline = Raceline.from_centerline_file(centerline_csv)
    runoff = RunoffMap(centerline, directory / f"{name}_runoff.json")
    runoff.rasterize(track)
    digest = hashlib.sha256()
    for path in sorted(directory.iterdir()):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return TrackAssets(track, centerline, digest.hexdigest(), runoff)


def add_circuit(survey: Path, name: str | None = None) -> Path:
    """Build `data/circuits/<name>/` from a survey CSV; returns the directory."""
    name = name or survey.stem
    if name.casefold() in {n.casefold() for n in EVENT_TRACKS}:
        raise ValueError(f"{name} is one of the organizers' bundled circuits")
    rows = np.loadtxt(survey, delimiter=",", ndmin=2)
    if rows.shape[0] < 3 or rows.shape[1] != 4 or not np.isfinite(rows).all() or np.any(rows[:, 2:] <= 0):
        raise ValueError("survey must have at least three finite x,y,right-width,left-width rows with positive widths")
    rows[:, :2] = (rows[:, :2] - rows[0, :2]) * DISTANCE_SCALE
    rows[:, 2:] *= WIDTH_SCALE
    points = rows[:, :2]
    tangents = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    right = points - normals * (rows[:, 2:3] + VERGE_M)
    left = points + normals * (rows[:, 3:4] + VERGE_M)
    bounds = np.concatenate((right, left))
    origin = (np.floor(bounds.min(axis=0) / RESOLUTION) - 20) * RESOLUTION
    width, height = (np.ceil((bounds.max(axis=0) - origin) / RESOLUTION) + 21).astype(int)
    road = Image.new("L", (int(width), int(height)), 0)
    draw = ImageDraw.Draw(road)

    def pixels(edge: np.ndarray) -> list[tuple[int, int]]:
        x, y = np.rint((edge - origin) / RESOLUTION).astype(int).T
        return list(zip(x.tolist(), (height - 1 - y).tolist(), strict=True))

    inner, outer = pixels(right), pixels(left)
    for i in range(len(points)):
        j = (i + 1) % len(points)
        draw.polygon([inner[i], outer[i], outer[j], inner[j]], fill=255)

    directory = CIRCUITS_DIR / name
    directory.mkdir(parents=True, exist_ok=True)
    road.save(directory / f"{name}.png", optimize=True)
    (directory / f"{name}.yaml").write_text(
        yaml.safe_dump({"image": f"{name}.png"})
        + f"resolution: {RESOLUTION}\norigin: [{origin[0]:.2f}, {origin[1]:.2f}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.45\nfree_thresh: 0.196\n",
        encoding="utf-8",
    )
    np.savetxt(
        directory / f"{name}_centerline.csv", rows, delimiter=",", fmt="%.6f", header="x_m,y_m,w_tr_right_m,w_tr_left_m"
    )
    runoff = directory / f"{name}_runoff.json"
    if not runoff.exists():
        runoff.write_text(json.dumps({"track": name, "width_scale": WIDTH_SCALE, **DEFAULT_RUNOFF}, indent=2) + "\n")
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="build a circuit from a TUM-format survey CSV")
    add.add_argument("survey", type=Path)
    add.add_argument("--name")
    commands.add_parser("list", help="list every circuit")
    args = parser.parse_args()
    if args.command == "add":
        print(add_circuit(args.survey, args.name))
    else:
        print("\n".join(circuit_names()))


if __name__ == "__main__":
    main()
