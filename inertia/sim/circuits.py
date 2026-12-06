"""Bundled and procedurally generated circuits for the local simulator.

A `Circuit` is the same data the public simulator ships per track: a closed
centreline with right and left track widths (metres, about 0.4 m apart) and a
runoff description in the simulator's JSON format. Procedural circuits are
calibrated to the bundled ones (see `docs/SIMULATOR.md`) so a driver can practise
on layouts it has never seen, like the hidden circuits of rounds 5 and 6.
"""

import hashlib
import json
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from f1tenth_gym.envs.track import Raceline, Track
from f1tenth_gym.envs.track.track import TrackSpec
from simulation.grand_prix.circuits import EVENT_TRACKS, TRACKS_ROOT, track_name
from simulation.grand_prix.runoff import WIDTH_SCALE, RunoffMap
from simulation.grand_prix.time_trial import TrackAssets

SPACING_M = 0.4
RANDOM_PREFIX = "random:"


@dataclass(frozen=True)
class Circuit:
    name: str
    centerline: np.ndarray  # N×4: x_m, y_m, w_tr_right_m, w_tr_left_m
    runoff: dict[str, Any] = field(repr=False)

    @property
    def length_m(self) -> float:
        xy = self.centerline[:, :2]
        return float(np.sum(np.hypot(*(np.roll(xy, -1, axis=0) - xy).T)))

    def curvature(self) -> np.ndarray:
        """Signed curvature (1/m) at each centreline point; positive turns left."""
        return _curvature(self.centerline[:, 0], self.centerline[:, 1])


def load(spec: str) -> Circuit:
    """A bundled circuit by name (`spa`) or a procedural one by seed (`random:7`)."""
    if spec.casefold().startswith(RANDOM_PREFIX):
        return generate(int(spec[len(RANDOM_PREFIX) :]))
    return bundled(spec)


def bundled(name: str) -> Circuit:
    name = track_name(name)
    directory = TRACKS_ROOT / name
    centerline = np.loadtxt(directory / f"{name}_centerline.csv", delimiter=",")
    runoff = json.loads((directory / f"{name}_runoff.json").read_text(encoding="utf-8"))
    return Circuit(name, centerline, runoff)


def bundled_names() -> tuple[str, ...]:
    return EVENT_TRACKS


def _curvature(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    dx = np.roll(xs, -1) - np.roll(xs, 1)
    dy = np.roll(ys, -1) - np.roll(ys, 1)
    ddx = np.roll(xs, -1) - 2 * xs + np.roll(xs, 1)
    ddy = np.roll(ys, -1) - 2 * ys + np.roll(ys, 1)
    # Central differences with half-spacing h: x' = dx / 2h, x'' = ddx / h².
    return np.asarray(4 * (dx * ddy - dy * ddx) / np.maximum(np.hypot(dx, dy) ** 3, 1e-12))


def _smooth_periodic(rng: np.random.Generator, n: int, low: float, high: float, harmonics: int = 4) -> np.ndarray:
    """A smooth closed-loop profile between `low` and `high`."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    profile = np.zeros(n)
    for k in range(1, harmonics + 1):
        profile += rng.normal(0, 1 / k) * np.sin(k * t + rng.uniform(0, 2 * np.pi))
    span = np.ptp(profile)
    profile = (profile - profile.min()) / span if span > 0 else np.full(n, 0.5)
    return low + (high - low) * profile


def _min_clearance(xs: np.ndarray, ys: np.ndarray, skip: int) -> float:
    """Smallest distance between centreline points more than `skip` points apart along the loop."""
    stride = 2  # 0.8 m sampling is enough for clearance checks
    px, py = xs[::stride], ys[::stride]
    n = len(px)
    d = np.hypot(px[:, None] - px[None, :], py[:, None] - py[None, :])
    index = np.arange(n)
    gap = np.abs(index[:, None] - index[None, :])
    gap = np.minimum(gap, n - gap)
    d[gap * stride <= skip] = np.inf
    return float(d.min())


def _random_runoff(rng: np.random.Generator) -> dict[str, Any]:
    def profile() -> dict[str, Any]:
        kind = rng.choice(["grass", "asphalt", "gravel", "mixed"])
        bands = {
            "grass": {"grass": float(rng.uniform(4, 12))},
            "asphalt": {"asphalt": float(rng.uniform(4, 20)), "grass": float(rng.uniform(2, 6))},
            "gravel": {"asphalt": float(rng.uniform(1, 3)), "gravel": float(rng.uniform(5, 15))},
            "mixed": {
                "flat": float(rng.uniform(0.5, 1.5)),
                "asphalt": float(rng.uniform(2, 8)),
                "grass": float(rng.uniform(2, 8)),
            },
        }[str(kind)]
        barrier = str(rng.choice(["armco", "concrete", "tecpro", "tyres"]))
        return {"bands_m": bands, "barrier": barrier}

    cuts = np.sort(rng.uniform(0, 1, 2 * int(rng.integers(2, 6))))
    sections = []
    for i, (start, end) in enumerate(zip(cuts[::2], cuts[1::2], strict=True)):
        if end - start < 0.02:
            continue
        section: dict[str, Any] = {"name": f"section {i}", "start": float(start), "end": float(end)}
        for side in ("left", "right"):
            if rng.random() < 0.7:
                section[side] = profile()
        if "left" in section or "right" in section:
            sections.append(section)
    return {"track": "procedural", "width_scale": WIDTH_SCALE, "default": profile(), "sections": sections}


def _layout(rng: np.random.Generator, length_m: float, step_m: float = 0.1) -> tuple[np.ndarray, np.ndarray] | None:
    """A closed centreline built corner by corner, or None if the draw is unusable.

    Draws 10–21 corners of 30–170°, turns some of them the other way so the lap
    still turns 360° in total, gives each an arc radius, and spreads the remaining
    length over the straights between them. Curvature is smoothed over 3 m, like
    a transition curve, then integrated; the small closure gap is spread along the lap.
    """
    corners = int(rng.integers(10, 22))
    angle = rng.uniform(math.radians(30), math.radians(170), corners)
    if angle.sum() < 2 * np.pi:
        return None
    for i in rng.permutation(corners):
        if rng.random() < 0.6 and angle.sum() - 2 * angle[i] >= 0.85 * 2 * np.pi:
            angle[i] = -angle[i]
    angle *= 2 * np.pi / angle.sum()
    radius = rng.uniform(1.4, 8.0, corners)
    arcs = np.abs(angle) * radius
    if arcs.sum() > 0.7 * length_m:
        radius *= 0.7 * length_m / arcs.sum()
        arcs = np.abs(angle) * radius
    if radius.min() < 1.3:
        return None
    straights = rng.dirichlet(np.full(corners, 1.2)) * (length_m - arcs.sum())

    steps = round(length_m / step_m)
    kappa = np.zeros(steps)
    s = 0.0
    for turn, r, arc, straight in zip(angle, radius, arcs, straights, strict=True):
        s += straight
        kappa[round(s / step_m) : round((s + arc) / step_m)] = math.copysign(1 / r, turn)
        s += arc
    width = round(3.0 / step_m) | 1
    padded = np.r_[kappa[-width:], kappa, kappa[:width]]
    smooth = np.convolve(padded, np.ones(width) / width, "same")[width:-width]
    smooth *= 2 * np.pi / (smooth.sum() * step_m)
    heading = np.cumsum(smooth) * step_m
    x = np.cumsum(np.cos(heading)) * step_m
    y = np.cumsum(np.sin(heading)) * step_m
    fraction = np.arange(1, steps + 1) / steps
    x -= x[-1] * fraction
    y -= y[-1] * fraction
    # Resample every 0.4 m of arc length; half the circuits run clockwise.
    closed_x, closed_y = np.r_[x[-1:], x], np.r_[y[-1:], y]
    s = np.r_[0, np.cumsum(np.hypot(np.diff(closed_x), np.diff(closed_y)))]
    samples = np.linspace(0, s[-1], round(s[-1] / SPACING_M), endpoint=False)
    xs, ys = np.interp(samples, s, closed_x), np.interp(samples, s, closed_y)
    if rng.random() < 0.5:
        xs, ys = xs[::-1], ys[::-1]
    return xs.copy(), ys.copy()


def generate(
    seed: int,
    *,
    length_m: tuple[float, float] = (320.0, 580.0),
    half_width_m: tuple[float, float] = (0.6, 1.3),
    max_curvature: float = 1.2,
    attempts: int = 1000,
) -> Circuit:
    """A random closed circuit, deterministic in `seed`.

    Layouts that turn tighter than `max_curvature`, fold the inside edge or pass
    too close to themselves are rejected and redrawn (about 1 in 15 is kept). The
    start line goes on the straightest 30 m, as on a real grid.
    """
    rng = np.random.default_rng([seed, 0x51A])
    clearance = 2 * half_width_m[1] + 1.6
    for _ in range(attempts):
        drawn = _layout(rng, float(rng.uniform(*length_m)))
        if drawn is None:
            continue
        xs, ys = drawn
        n = len(xs)
        kappa = _curvature(xs, ys)
        if np.abs(kappa).max() > max_curvature:
            continue
        right = _smooth_periodic(rng, n, *half_width_m)
        left = np.clip(right + _smooth_periodic(rng, n, -0.15, 0.15), *half_width_m)
        if np.any(np.abs(kappa) * np.maximum(left, right) > 0.8):
            continue  # the inside edge would fold over itself
        if _min_clearance(xs, ys, skip=round(25 / SPACING_M)) < clearance:
            continue

        window = round(30 / SPACING_M)
        straightness = np.convolve(np.r_[np.abs(kappa), np.abs(kappa)[:window]], np.ones(window), "valid")[:n]
        start = int(np.argmin(straightness))
        xs, ys = np.roll(xs, -start), np.roll(ys, -start)
        right, left = np.roll(right, -start), np.roll(left, -start)
        centerline = np.c_[xs - xs[0], ys - ys[0], right, left]
        return Circuit(f"{RANDOM_PREFIX}{seed}", centerline, _random_runoff(rng))
    raise RuntimeError(f"no valid circuit for seed {seed} after {attempts} attempts")


def to_assets(circuit: Circuit, resolution_m: float = 0.05) -> TrackAssets:
    """The public simulator's `TrackAssets` (occupancy map, runoff) for any circuit."""
    centerline = circuit.centerline
    xs, ys = centerline[:, 0], centerline[:, 1]
    spec = TrackSpec(
        name=circuit.name,
        image=None,
        resolution=resolution_m,
        origin=(float(xs.min()), float(ys.min()), 0.0),
        negate=0,
        occupied_thresh=0.45,
        free_thresh=0.196,
    )
    line = Raceline(np.r_[xs, xs[0]], np.r_[ys, ys[0]], np.ones(len(xs) + 1))
    track = Track(spec=spec, occupancy_map=np.zeros((1, 1), np.float32), centerline=line, raceline=line)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "runoff.json"
        runoff_json = json.dumps(circuit.runoff, sort_keys=True)
        path.write_text(runoff_json, encoding="utf-8")
        runoff = RunoffMap(centerline, path)
    runoff.rasterize(track)
    digest = hashlib.sha256(centerline.tobytes() + runoff_json.encode()).hexdigest()
    return TrackAssets(track, centerline, digest, runoff)


def describe(circuit: Circuit) -> dict[str, Any]:
    kappa = np.abs(circuit.curvature())
    widths = circuit.centerline[:, 2:]
    corners = np.flatnonzero(np.diff((kappa > 0.15).astype(int)) == 1)
    return {
        "name": circuit.name,
        "length_m": round(circuit.length_m, 1),
        "points": len(circuit.centerline),
        "half_width_m": [round(float(widths.min()), 2), round(float(widths.max()), 2)],
        "max_curvature": round(float(kappa.max()), 2),
        "corners": len(corners),
        "direction": "anticlockwise" if _signed_area(circuit) > 0 else "clockwise",
        "mean_curvature_deg_per_m": round(math.degrees(float(kappa.mean())), 2),
    }


def _signed_area(circuit: Circuit) -> float:
    x, y = circuit.centerline[:, 0], circuit.centerline[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
