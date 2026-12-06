"""Build a periodic metric corridor and optimize a line inside its two measured edges."""

import logging
import math
from dataclasses import dataclass

import numpy as np

SAMPLE_M = 0.5
EDGE_MARGIN_M = 0.40
_LOG = logging.getLogger(__name__)


def _smooth(values: np.ndarray, radius: int) -> np.ndarray:
    weights = np.arange(1, radius + 2)
    weights = np.r_[weights, weights[-2::-1]]
    return np.convolve(np.pad(values, radius, mode="wrap"), weights / weights.sum(), mode="valid")


def _second(values: np.ndarray) -> np.ndarray:
    return np.asarray(np.roll(values, 1, axis=0) - 2 * values + np.roll(values, -1, axis=0))


def _offsets(curvature: np.ndarray, limit: np.ndarray, step: float) -> np.ndarray:
    # Linearized curvature of a normal offset: k + d'' + k²d.
    base = curvature * step**2
    contraction = (curvature * step) ** 2
    preconditioner = (4 * np.sin(np.pi * np.fft.rfftfreq(len(limit))) ** 2) ** 2 + 0.00001
    offset = np.zeros_like(limit)
    residual = base
    loss = float(residual @ residual)
    for _ in range(36):
        gradient = _second(residual) + contraction * residual
        direction = np.fft.irfft(np.fft.rfft(gradient) / preconditioner, n=len(limit))
        for rate in (0.8, 0.2, 0.05):
            candidate = np.clip(offset - rate * direction, -limit, limit)
            error = base + _second(candidate) + contraction * candidate
            energy = float(error @ error)
            if energy < loss - 1e-12:
                offset, residual, loss = candidate, error, energy
                break
        else:
            break
    return offset


def _close_headings(heading: np.ndarray) -> np.ndarray | None:
    """Distribute position drift by rotating segments without changing their lengths."""
    original = heading
    for _ in range(5):
        tangent = np.column_stack((np.cos(heading), np.sin(heading)))
        residual = tangent.mean(axis=0)
        error = np.linalg.norm(residual)
        _LOG.debug("Closure residual %.6f (target < 1e-6, limit 0.35)", error)
        if error < 1e-6:
            return heading
        if error > 0.35:
            return None
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        jacobian = normal.T @ normal / len(heading)
        determinant = np.linalg.det(jacobian)
        _LOG.debug("Closure conditioning determinant %.4f (minimum 0.025)", determinant)
        if determinant < 0.025:
            return None
        heading = heading - normal @ np.linalg.solve(jacobian, residual)
        correction = np.max(np.abs(heading - original))
        _LOG.debug("Closure maximum heading correction %.4f rad (limit 0.55)", correction)
        if correction > 0.55:
            return None
    return None


@dataclass(frozen=True)
class Track:
    step: float
    centre: np.ndarray
    tangent: np.ndarray
    right: np.ndarray
    left: np.ndarray
    line: np.ndarray
    speed_squared: np.ndarray
    curvature: np.ndarray
    observed: np.ndarray

    @property
    def length(self) -> float:
        return self.step * len(self.centre)

    def indices(self, station: np.ndarray) -> np.ndarray:
        return np.rint(station / self.step).astype(int) % len(self.centre)


def build_track(
    distance: float,
    samples: list[tuple[float, float, float]],
    odometry: list[tuple[float, float]] | None = None,
) -> Track | None:
    """Samples are station, signed midpoint curvature, and measured perpendicular width."""
    _LOG.debug("Map distance %.2f m (range 30–2500), %d samples (minimum %.1f)", distance, len(samples), distance / 3)
    if not 30 <= distance <= 2500 or len(samples) < distance / 3:
        return None
    count = math.ceil(distance / SAMPLE_M)
    step = distance / count
    sample_station, curvature, width = np.asarray(samples).T
    bins = np.rint(sample_station / step).astype(int) % count
    weights = np.bincount(bins, minlength=count)
    observed = np.flatnonzero(weights)
    relative_index = np.arange(count)
    nearest = np.searchsorted(observed, relative_index)
    before = (relative_index - observed[(nearest - 1) % len(observed)]) % count
    after = (observed[nearest % len(observed)] - relative_index) % count
    gap = np.minimum(before, after) * step
    max_gap, coverage = np.max(gap), np.mean(gap < 4.0)
    _LOG.debug("Map edge coverage %.3f (minimum 0.42), max nearest-edge gap %.2f m", coverage, max_gap)
    if (odometry is None and max_gap > 2.5) or coverage < 0.42:
        return None

    def resample(data: np.ndarray, radius: int) -> np.ndarray:
        sums = np.bincount(bins, weights=data, minlength=count)
        return _smooth(np.interp(np.arange(count), observed, sums[observed] / weights[observed], period=count), radius)

    curvature = resample(curvature, 4)
    if odometry:
        station, steering_curvature = np.asarray(odometry).T
        predicted = _smooth(np.interp(relative_index * step, station, steering_curvature, period=distance), 6)
        # A near-field edge fit can miss turn-in or see the wrong edge. Bound its influence
        # on integrated heading, while retaining measured widths for the corridor.
        vision_weight = np.clip(1.0 - gap / 2.5, 0.0, 1.0)
        correction = np.clip(curvature - predicted, -0.08, 0.08)
        curvature = predicted + 0.5 * vision_weight * correction
    turning = float(curvature.sum() * step)
    _LOG.debug("Map net turning %.3f rad (absolute range 3.1–9.5)", turning)
    if not 3.1 < abs(turning) < 9.5:
        return None
    # Distribute loop closure instead of placing a kink across the start line.
    curvature += (math.copysign(math.tau, turning) - turning) / distance
    heading = _close_headings(np.r_[0.0, np.cumsum(curvature[:-1]) * step])
    if heading is None:
        return None
    curvature = np.diff(np.r_[heading, heading[0] + math.copysign(math.tau, turning)]) / step
    tangent = np.column_stack((np.cos(heading), np.sin(heading)))
    centre = np.vstack((np.zeros(2), np.cumsum(tangent[:-1] * step, axis=0)))
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    half_width = resample(width, 4) * 0.5
    min_width = np.min(half_width)
    _LOG.debug("Map minimum half width %.2f m (must exceed %.2f)", min_width, EDGE_MARGIN_M)
    if min_width <= EDGE_MARGIN_M:
        return None
    right = centre - half_width[:, None] * normal
    left = centre + half_width[:, None] * normal
    offset = _offsets(curvature, half_width - EDGE_MARGIN_M, step)
    line = centre + offset[:, None] * normal
    segments = np.roll(line, -1, axis=0) - line
    lengths = np.linalg.norm(segments, axis=1)
    shortest = np.min(lengths)
    _LOG.debug("Map shortest line segment %.3f m (minimum %.3f)", shortest, 0.2 * step)
    if shortest < 0.2 * step:
        return None
    prev = np.roll(segments, 1, axis=0)
    cross = prev[:, 0] * segments[:, 1] - prev[:, 1] * segments[:, 0]
    turn = np.arctan2(cross, np.sum(prev * segments, axis=1))
    line_curvature = np.abs(turn) / ((lengths + np.roll(lengths, 1)) * 0.5)
    speed_squared = np.minimum(7.8**2, 4.2 / np.maximum(line_curvature, 1e-4))
    # A duplicated backward pass sees braking zones across the start line.
    profile = np.tile(speed_squared, 2)
    for i in range(len(profile) - 2, -1, -1):
        profile[i] = min(profile[i], profile[i + 1] + 2 * 3.4 * lengths[i % count])
    return Track(step, centre, tangent, right, left, line, profile[:count], curvature, gap <= 2.0)
