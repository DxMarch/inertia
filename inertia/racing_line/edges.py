"""Measure both road edges on the camera ground plane."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Corridor:
    # Polynomial coefficients in ascending order, metres in the car frame (left positive).
    right: np.ndarray
    left: np.ndarray
    near: float
    far: float

    @property
    def centre(self) -> np.ndarray:
        return np.asarray((self.right + self.left) * 0.5)

    def bounds(self, forward: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.polynomial.polynomial.polyval(forward, self.right), np.polynomial.polynomial.polyval(
            forward, self.left
        )


@lru_cache(maxsize=4)
def _ground_rows(height: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    focal = width / (2 * np.tan(np.deg2rad(50)))
    pitch = np.deg2rad(8)
    rows = np.arange(height - 1, -1, -1)
    y = rows + 0.5 - height / 2
    scale = 0.2 / np.maximum(focal * np.sin(pitch) + y * np.cos(pitch), 1e-6)
    forward = (focal * np.cos(pitch) - y * np.sin(pitch)) * scale
    valid = (forward >= 0.9) & (forward <= 4.25)
    lateral = (width / 2 - np.arange(width) - 0.5) * scale[valid, None]
    return rows[valid], forward[valid], lateral


@lru_cache(maxsize=64)
def _fit_basis(height: int, width: int, first: int, last: int) -> tuple[np.ndarray, np.ndarray]:
    x = _ground_rows(height, width)[1][first:last]
    features = np.column_stack((np.ones_like(x), x, x * x))
    return features, np.linalg.pinv(features)


def measure(frame: np.ndarray) -> Corridor | None:
    height, width = frame.shape[:2]
    rows, forward, lateral = _ground_rows(height, width)
    red, green, blue = frame[rows].astype(np.int16).transpose(2, 0, 1)
    road = (np.abs(red - green) <= 23) & (np.abs(blue - green) <= 26) & (green >= 14) & (green <= 245)
    pairs: list[tuple[float, float]] = []
    first = 0
    centre = 0.0
    for i, strip in enumerate(road):
        edges = np.flatnonzero(np.diff(strip, prepend=False, append=False))
        pitch = lateral[i, 0] - lateral[i, 1]
        join = np.flatnonzero((edges[2::2] - edges[1:-1:2]) * pitch <= 0.12)
        edges = np.delete(edges, np.ravel(np.column_stack((2 * join + 1, 2 * join + 2))))
        start, end = edges[::2], edges[1::2] - 1
        low, high = lateral[i, end] - pitch * 0.5, lateral[i, start] + pitch * 0.5
        gap = np.maximum(low - centre, centre - high)
        score = np.maximum(gap, 0.0) + 0.1 * np.abs((low + high) / 2 - centre)
        score[high - low < 0.75] = np.inf
        j = int(np.argmin(score)) if len(score) else -1
        if (
            j < 0
            or not np.isfinite(score[j])
            or gap[j] > 0.35
            or start[j] == 0
            or end[j] == width - 1
            or high[j] - low[j] > 4.5
        ):
            if pairs:
                break
            first = i + 1
            continue
        centre = float((low[j] + high[j]) / 2)
        pairs.append((low[j], high[j]))
    if len(pairs) < 6:
        return None
    last = first + len(pairs)
    x = forward[first:last]
    if x[0] > 1.65 or x[-1] < 2.65 or x[-1] - x[0] < 1.4:
        return None
    measured = np.asarray(pairs)
    features, basis = _fit_basis(height, width, first, last)
    coefficients = basis @ measured
    fitted = features @ coefficients
    if np.max(np.abs(fitted - measured)) > 0.20 or abs(coefficients[2].mean()) > 0.37:
        return None
    return Corridor(coefficients[:, 0], coefficients[:, 1], float(x[0]), float(x[-1]))
