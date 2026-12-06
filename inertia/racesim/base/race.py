"""Centreline geometry for local practice and training."""

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TrackProjection:
    s_m: float
    lateral_m: float
    segment_index: int
    distance_m: float


class TrackGeometry:
    """Closed piecewise-linear centreline with per-point track widths."""

    def __init__(self, xs: np.ndarray, ys: np.ndarray, w_right: np.ndarray, w_left: np.ndarray) -> None:
        self.xs = np.asarray(xs, dtype=np.float64).reshape(-1)
        self.ys = np.asarray(ys, dtype=np.float64).reshape(-1)
        self.w_right = np.asarray(w_right, dtype=np.float64).reshape(-1)
        self.w_left = np.asarray(w_left, dtype=np.float64).reshape(-1)
        n = self.xs.shape[0]
        if n < 8 or self.ys.shape[0] != n or self.w_right.shape[0] != n or self.w_left.shape[0] != n:
            raise ValueError("centreline arrays must have the same length of at least 8")
        if np.linalg.norm([self.xs[0] - self.xs[-1], self.ys[0] - self.ys[-1]]) < 1e-9:
            self.xs = self.xs[:-1]
            self.ys = self.ys[:-1]
            self.w_right = self.w_right[:-1]
            self.w_left = self.w_left[:-1]
            n -= 1
        if np.any(self.w_right <= 0) or np.any(self.w_left <= 0):
            raise ValueError("track widths must be positive")
        next_x = np.roll(self.xs, -1)
        next_y = np.roll(self.ys, -1)
        self.seg_dx = next_x - self.xs
        self.seg_dy = next_y - self.ys
        self.seg_len = np.hypot(self.seg_dx, self.seg_dy)
        if np.any(self.seg_len <= 1e-9):
            raise ValueError("centreline contains duplicate consecutive points")
        self.cumulative_s = np.concatenate([[0.0], np.cumsum(self.seg_len)[:-1]])
        self.length_m = float(np.sum(self.seg_len))
        self.seg_tx = self.seg_dx / self.seg_len
        self.seg_ty = self.seg_dy / self.seg_len
        self.n = len(self.xs)

    @classmethod
    def from_csv(cls, path: str | Path) -> "TrackGeometry":
        skiprows = 0
        with Path(path).open("r", encoding="utf-8") as source:
            for line in source:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    skiprows += 1
                    continue
                try:
                    float(stripped.split(",", 1)[0])
                except ValueError:
                    skiprows += 1
                break
        data = np.loadtxt(path, delimiter=",", comments="#", skiprows=skiprows)
        if data.ndim != 2 or data.shape[1] < 4:
            raise ValueError("centreline CSV must have x_m,y_m,w_tr_right_m,w_tr_left_m columns")
        return cls(data[:, 0], data[:, 1], data[:, 2], data[:, 3])

    def point_at(self, s_m: float, lateral_m: float = 0.0) -> tuple[float, float, float]:
        sm = float(s_m) % self.length_m
        index = int(np.searchsorted(self.cumulative_s, sm, side="right") - 1)
        index = min(max(index, 0), self.n - 1)
        along = (sm - self.cumulative_s[index]) / self.seg_len[index]
        along = min(max(along, 0.0), 1.0)
        x = self.xs[index] + self.seg_dx[index] * along
        y = self.ys[index] + self.seg_dy[index] * along
        yaw = math.atan2(self.seg_dy[index], self.seg_dx[index])
        x += -math.sin(yaw) * lateral_m
        y += math.cos(yaw) * lateral_m
        return float(x), float(y), float(yaw)

    def width_at(self, s_m: float) -> tuple[float, float]:
        sm = s_m % self.length_m
        i = int(np.searchsorted(self.cumulative_s, sm, side="right")) - 1
        j = (i + 1) % self.n
        t = (sm - self.cumulative_s[i]) / self.seg_len[i]
        return (float((1 - t) * self.w_right[i] + t * self.w_right[j]),
                float((1 - t) * self.w_left[i] + t * self.w_left[j]))

    def project(self, x: float, y: float, last_segment: int | None = None, *, window: int = 48) -> TrackProjection:
        if last_segment is None:
            candidates = np.arange(self.n)
        else:
            candidates = (int(last_segment) + np.arange(-window, window + 1)) % self.n
        p0x = self.xs[candidates]
        p0y = self.ys[candidates]
        dx = self.seg_dx[candidates]
        dy = self.seg_dy[candidates]
        length2 = dx * dx + dy * dy
        t = ((x - p0x) * dx + (y - p0y) * dy) / length2
        t = np.clip(t, 0.0, 1.0)
        proj_x = p0x + t * dx
        proj_y = p0y + t * dy
        off_x = x - proj_x
        off_y = y - proj_y
        dist2 = off_x * off_x + off_y * off_y
        best = int(np.argmin(dist2))
        segment = int(candidates[best])
        tb = float(t[best])
        s = float((self.cumulative_s[segment] + tb * self.seg_len[segment]) % self.length_m)
        tx = self.seg_tx[segment]
        ty = self.seg_ty[segment]
        lateral = float(off_x[best] * -ty + off_y[best] * tx)
        return TrackProjection(s, lateral, segment, float(math.sqrt(dist2[best])))
