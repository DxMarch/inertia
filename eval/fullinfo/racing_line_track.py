# Vendored unchanged from DxMarch/inertia branch claude/perfect-path-baseline-bnw1fx (24828b0), inertia/racing_line/track.py.
# Only the Track class is used here; it is built from the simulator's own centreline (not tracks/*.csv).
"""Known circuits: centreline, track edges, a racing line and its speed profile.

The centrelines in `tracks/` are copied unchanged from the organizers' public
simulator (`cognition-grand-prix-sim`, `simulation/tracks/<name>/<name>_centerline.csv`
at the commit pinned in `pyproject.toml`). Each row is x, y, right width, left width.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

TRACKS_DIR = Path(__file__).resolve().parent / "tracks"
KNOWN_TRACKS = ("Spielberg", "Silverstone", "Spa", "Zandvoort")


@dataclass(frozen=True)
class LineParams:
    """Racing line and speed profile settings, tuned on local `gp-sim` laps."""

    edge_margin_m: float = 0.36  # keep the car's centre this far inside each edge
    lateral_accel: float = 5.6  # m/s², sets corner speeds
    braking: float = 4.0  # m/s²
    acceleration: float = 3.5  # m/s²
    max_speed: float = 7.8  # m/s; the local simulator clips targets at 8


def _closed_curvature(xs: np.ndarray, ys: np.ndarray, spacing: int = 1) -> np.ndarray:
    """Signed curvature (left positive) per unit of the point index, over ±`spacing` points."""
    dx = (np.roll(xs, -spacing) - np.roll(xs, spacing)) / (2 * spacing)
    dy = (np.roll(ys, -spacing) - np.roll(ys, spacing)) / (2 * spacing)
    ddx = (np.roll(xs, -spacing) - 2 * xs + np.roll(xs, spacing)) / spacing**2
    ddy = (np.roll(ys, -spacing) - 2 * ys + np.roll(ys, spacing)) / spacing**2
    return np.asarray((dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-12))


def _smooth(values: np.ndarray, passes: int) -> np.ndarray:
    for _ in range(passes):
        values = (np.roll(values, 1) + 2 * values + np.roll(values, -1)) / 4
    return values


class Track:
    """A closed circuit resampled every `step_m`, with a racing line as lateral offsets."""

    def __init__(self, name: str, centreline: np.ndarray, params: LineParams, step_m: float = 0.1) -> None:
        self.name = name
        self.params = params
        xs, ys, w_right, w_left = centreline[:, :4].T
        if np.hypot(xs[0] - xs[-1], ys[0] - ys[-1]) < 1e-9:
            xs, ys, w_right, w_left = xs[:-1], ys[:-1], w_right[:-1], w_left[:-1]
        seg = np.hypot(np.diff(xs, append=xs[0]), np.diff(ys, append=ys[0]))
        knots = np.concatenate([[0.0], np.cumsum(seg)])
        self.length_m = float(knots[-1])
        count = int(round(self.length_m / step_m))
        self.step_m = self.length_m / count
        self.s = np.arange(count) * self.step_m

        def resample(values: np.ndarray) -> np.ndarray:
            return np.asarray(np.interp(self.s, knots, np.append(values, values[0])))

        self.cx, self.cy = resample(xs), resample(ys)
        self.w_right, self.w_left = resample(w_right), resample(w_left)
        half = max(1, int(round(0.3 / self.step_m)))
        tx = _smooth(np.roll(self.cx, -half) - np.roll(self.cx, half), 10)
        ty = _smooth(np.roll(self.cy, -half) - np.roll(self.cy, half), 10)
        norm = np.hypot(tx, ty)
        self.tx, self.ty = tx / norm, ty / norm
        self.nx, self.ny = -self.ty, self.tx  # left normal
        self.offset = self._racing_offsets()
        self.rx = self.cx + self.nx * self.offset
        self.ry = self.cy + self.ny * self.offset
        spacing = max(1, int(round(0.4 / self.step_m)))
        self.curvature = _smooth(_closed_curvature(self.rx, self.ry, spacing), 10)
        self.speed = self._speed_profile()

    def _racing_offsets(self) -> np.ndarray:
        """Minimum-curvature line: accelerated projected gradient on a 0.25 m grid."""
        margin = self.params.edge_margin_m
        stride = max(1, int(round(0.25 / self.step_m)))
        cx, cy = self.cx[::stride], self.cy[::stride]
        nx, ny = self.nx[::stride], self.ny[::stride]
        low = -np.maximum(self.w_right[::stride] - margin, 0.0)
        high = np.maximum(self.w_left[::stride] - margin, 0.0)

        def second(values: np.ndarray) -> np.ndarray:
            return np.asarray(np.roll(values, 1) - 2 * values + np.roll(values, -1))

        offset = np.zeros_like(cx)
        previous = offset
        momentum = offset
        for iteration in range(3000):
            px, py = cx + nx * momentum, cy + ny * momentum
            grad = second(second(px)) * nx + second(second(py)) * ny
            updated = np.clip(momentum - grad / 20, low, high)
            momentum = updated + (iteration / (iteration + 3)) * (updated - previous)
            previous = updated
        fine = np.arange(len(self.s)) / stride
        return np.asarray(np.interp(fine, np.arange(len(cx) + 1), np.append(previous, previous[0])))

    def _speed_profile(self) -> np.ndarray:
        p = self.params
        limit = np.minimum(p.max_speed, np.sqrt(p.lateral_accel / np.maximum(np.abs(self.curvature), 1e-4)))
        ds = self.step_m
        speed = limit.copy()
        n = len(speed)
        for _ in range(2):  # two laps of passes settle the wrap-around
            for i in range(2 * n):
                j, k = i % n, (i - 1) % n
                speed[j] = min(speed[j], np.sqrt(speed[k] ** 2 + 2 * p.acceleration * ds))
            for i in range(2 * n, 0, -1):
                j, k = i % n, (i + 1) % n
                speed[j] = min(speed[j], np.sqrt(speed[k] ** 2 + 2 * p.braking * ds))
        return np.asarray(speed)

    def index(self, s_m: float) -> int:
        return int(round(s_m / self.step_m)) % len(self.s)

    def wrap(self, s_m: float) -> float:
        return s_m % self.length_m


@lru_cache(maxsize=8)
def load_track(name: str, params: LineParams = LineParams()) -> Track:
    data = np.loadtxt(TRACKS_DIR / f"{name}.csv", delimiter=",", comments="#")
    return Track(name, data, params)


def track_lengths() -> dict[str, float]:
    lengths = {}
    for name in KNOWN_TRACKS:
        data = np.loadtxt(TRACKS_DIR / f"{name}.csv", delimiter=",", comments="#")
        xs, ys = data[:, 0], data[:, 1]
        lengths[name] = float(np.sum(np.hypot(np.diff(xs, append=xs[0]), np.diff(ys, append=ys[0]))))
    return lengths
