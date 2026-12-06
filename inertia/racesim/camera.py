"""Godot-style onboard camera for the local simulator.

Same geometry as the organizers' cameras (100° horizontal FOV, 0.20 m height, 8° pitch) but
drawn the way the race's Godot camera looks in the dataset: 320×240, a blue sky gradient, flat
single-colour ground (tan, olive or green), tarmac with soft low-frequency mottling, thin white
edge lines, no kerbs, and other cars as coloured open-wheel shapes.
"""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from inertia.racesim.track import RaceTrack

CAR_LENGTH_M, CAR_WIDTH_M, CAR_HEIGHT_M = 0.58, 0.31, 0.10
CAR_COLOURS = ((200, 30, 30), (40, 90, 210), (235, 175, 20), (30, 150, 70), (230, 230, 230))
GROUNDS = ((182, 152, 84), (140, 142, 74), (104, 140, 72), (160, 160, 90))
TARMACS = ((78, 78, 82), (100, 86, 96), (96, 90, 82), (86, 84, 92))
KERB_RED, KERB_WHITE = (200, 40, 40), (235, 235, 230)
KERB_STRIPE_M = 0.15
SURFACE_COLOURS = {
    "asphalt": (108, 108, 112),
    "concrete": (168, 168, 162),
    "bonded_gravel": (150, 132, 98),
    "gravel": (192, 172, 128),
}
BARRIER_COLOURS = {
    "armco": (175, 178, 182),
    "concrete": (215, 215, 210),
    "tyres": (30, 30, 30),
    "tecpro": (40, 70, 160),
    "safer": (205, 205, 200),
}


@dataclass(frozen=True)
class Look:
    """Colours of one rendered world; `Look.sample` draws the variety seen across the dataset."""

    ground: tuple[int, int, int] = GROUNDS[0]
    tarmac: tuple[int, int, int] = TARMACS[0]
    line: tuple[int, int, int] = (235, 225, 220)
    sky_top: tuple[int, int, int] = (62, 104, 178)
    sky_horizon: tuple[int, int, int] = (196, 208, 222)
    tarmac_mottle: float = 14.0
    ground_mottle: float = 6.0
    line_width_m: float = 0.045
    kerbs: bool = True  # red and white flat and sawtooth kerbs from the map's runoff profiles
    runoff: bool = True  # asphalt, concrete and gravel run-off and barriers from the same profiles
    sun: tuple[float, float] | None = None  # (column, row) as image fractions

    @classmethod
    def sample(cls, rng: np.random.Generator) -> "Look":
        def jitter(colour: tuple[int, int, int], amount: float) -> tuple[int, int, int]:
            r, g, b = np.clip(np.asarray(colour) + rng.normal(0, amount, 3), 0, 255).astype(int)
            return int(r), int(g), int(b)

        sun = (float(rng.uniform(0.1, 0.9)), float(rng.uniform(-0.05, 0.15))) if rng.random() < 0.4 else None
        return cls(
            ground=jitter(GROUNDS[rng.integers(len(GROUNDS))], 10),
            tarmac=jitter(TARMACS[rng.integers(len(TARMACS))], 6),
            tarmac_mottle=float(rng.uniform(8, 20)),
            sun=sun,
        )


def _mottle(shape: tuple[int, int], rng: np.random.Generator, scale_px: float) -> np.ndarray:
    """Zero-mean, unit-std smooth noise with features about `scale_px` texels across."""
    small = (max(2, int(shape[0] / scale_px)), max(2, int(shape[1] / scale_px)))
    noise = rng.normal(0, 1, small).astype(np.float32)
    big = cv2.resize(noise, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    return big / max(float(big.std()), 1e-6)


def build_texture(track: RaceTrack, look: Look, *, res: float = 0.025, margin: float = 8.0, seed: int = 0):
    """Top-down texture of the circuit: ground, tarmac and edge lines, at `res` metres per texel."""
    rng = np.random.default_rng(seed)
    g = track.geometry
    x0, y0 = g.xs.min() - margin, g.ys.min() - margin
    w = int((g.xs.max() + margin - x0) / res)
    h = int((g.ys.max() + margin - y0) / res)

    def pixels(lateral: np.ndarray) -> np.ndarray:
        heading = np.arctan2(np.roll(g.seg_dy, 1) + g.seg_dy, np.roll(g.seg_dx, 1) + g.seg_dx)
        px = g.xs - np.sin(heading) * lateral
        py = g.ys + np.cos(heading) * lateral
        return np.stack([(px - x0) / res, (py - y0) / res], 1)

    def band(inner: np.ndarray, outer: np.ndarray) -> np.ndarray:
        mask = np.zeros((h, w), np.uint8)
        a, b = (np.rint(pixels(v) * 16).astype(np.int32) for v in (inner, outer))
        for i in range(g.n):
            j = (i + 1) % g.n
            cv2.fillConvexPoly(mask, np.array([a[i], b[i], b[j], a[j]]), 255, cv2.LINE_AA, 4)
        return mask.astype(np.float32) / 255

    road = band(-g.w_right, g.w_left)
    tex_layers = _runoff_layers(track, look, x0, y0, res, (h, w)) if look.kerbs or look.runoff else []
    lw = look.line_width_m
    lines = np.maximum(band(g.w_left - lw, g.w_left), band(-g.w_right, -g.w_right + lw))
    tex = np.empty((h, w, 3), np.float32)
    tex[:] = look.ground
    tex += (look.ground_mottle * _mottle((h, w), rng, 3.0 / res))[..., None]
    mottle = 0.75 * _mottle((h, w), rng, 1.5 / res) + 0.45 * _mottle((h, w), rng, 0.4 / res)
    tarmac = np.asarray(look.tarmac, np.float32) + (look.tarmac_mottle * mottle)[..., None]
    for mask, colour in tex_layers:
        alpha = mask.astype(np.float32)[..., None] / 255
        tex = tex * (1 - alpha) + (np.asarray(colour, np.float32) + 4 * mottle[..., None]) * alpha
    tex = tex * (1 - road[..., None]) + tarmac * road[..., None]
    tex = tex * (1 - lines[..., None]) + np.asarray(look.line, np.float32) * lines[..., None]
    return np.clip(tex, 0, 255).astype(np.uint8), (x0, y0, res)


def _runoff_layers(track: RaceTrack, look: Look, x0: float, y0: float, res: float, shape: tuple[int, int]):
    """Masks and colours of the run-off bands and kerbs beside the track, from the map's runoff profiles."""
    g, runoff = track.geometry, track.runoff
    step = KERB_STRIPE_M / 2
    stations = np.arange(0.0, g.length_m, step)
    masks: dict[tuple[int, int, int], np.ndarray] = {}

    def mask(colour: tuple[int, int, int]) -> np.ndarray:
        return masks.setdefault(colour, np.zeros(shape, np.uint8))

    def corner(s: float, lateral: float) -> tuple[int, int]:
        x, y, _ = g.point_at(s, lateral)
        return int(round((x - x0) / res * 16)), int(round((y - y0) / res * 16))

    segments = np.minimum(np.searchsorted(g.cumulative_s, stations, side="right") - 1, len(runoff.edges) - 1)
    for k, (s0, segment) in enumerate(zip(stations.tolist(), segments.tolist(), strict=True)):
        s1 = s0 + step * 1.05
        widths = g.width_at(float(s0))  # (right, left)
        for side, sign in ((0, -1.0), (1, 1.0)):
            profile = runoff.profiles[runoff.edges[segment, side]]
            inner = widths[side]
            for surface, band_width in profile.bands:
                outer = inner + band_width
                colour: tuple[int, int, int] | None = None
                if surface in ("flat", "sawtooth") and look.kerbs:
                    colour = KERB_RED if (k // 2) % 2 == 0 else KERB_WHITE
                elif surface in SURFACE_COLOURS and look.runoff:
                    colour = SURFACE_COLOURS[surface]
                if colour is not None:
                    quad = [
                        corner(s0, sign * inner),
                        corner(s0, sign * outer),
                        corner(s1, sign * outer),
                        corner(s1, sign * inner),
                    ]
                    cv2.fillConvexPoly(mask(colour), np.array(quad, np.int32), 255, cv2.LINE_AA, 4)
                inner = outer
            if look.runoff:
                barrier = BARRIER_COLOURS[profile.barrier]
                quad = [
                    corner(s0, sign * inner),
                    corner(s0, sign * (inner + 0.05)),
                    corner(s1, sign * (inner + 0.05)),
                    corner(s1, sign * inner),
                ]
                cv2.fillConvexPoly(mask(barrier), np.array(quad, np.int32), 255, cv2.LINE_AA, 4)
    return list(((m, c) for c, m in masks.items()))


@dataclass
class CarPose:
    x: float
    y: float
    yaw: float
    colour: tuple[int, int, int]


@dataclass
class RaceCamera:
    """Ground-plane renderer with a Godot-like look plus other cars drawn as projected boxes."""

    track: RaceTrack
    look: Look = field(default_factory=Look)
    width: int = 320
    height: int = 240
    hfov_deg: float = 100.0
    cam_height: float = 0.20
    pitch_deg: float = 8.0
    max_dist: float = 60.0
    seed: int = 0

    def __post_init__(self) -> None:
        self.tex, (self.x0, self.y0, self.res) = build_texture(self.track, self.look, seed=self.seed)
        w, h = self.width, self.height
        self.f = (w / 2) / math.tan(math.radians(self.hfov_deg) / 2)
        p = math.radians(self.pitch_deg)
        uu, vv = np.meshgrid(np.arange(w) - w / 2 + 0.5, np.arange(h) - h / 2 + 0.5)
        dx = self.f * math.cos(p) - vv * math.sin(p)
        dz = -self.f * math.sin(p) - vv * math.cos(p)
        ground = dz < -1e-6
        t = np.where(ground, self.cam_height / np.maximum(-dz, 1e-6), 0)
        self.gx = (dx * t).astype(np.float32)
        self.gy = (-uu * t).astype(np.float32)
        dist = np.hypot(self.gx, self.gy)
        self.ground = ground & (dist < self.max_dist)
        self.haze = (np.clip(dist / self.max_dist, 0, 1) ** 3 * 0.6)[..., None].astype(np.float32)
        rows = np.clip(np.arange(h) / max(1.0, float(np.argmax(ground[:, 0])) if ground[:, 0].any() else h), 0, 1)
        sky = (1 - rows[:, None, None] ** 1.6) * np.array(self.look.sky_top) + rows[:, None, None] ** 1.6 * np.array(
            self.look.sky_horizon
        )
        self.sky = np.broadcast_to(sky, (h, w, 3)).astype(np.float32).copy()
        if self.look.sun is not None:
            sx, sy = self.look.sun[0] * w, self.look.sun[1] * h
            r2 = (uu + w / 2 - sx) ** 2 + (vv + h / 2 - sy) ** 2
            glow = np.exp(-r2 / (2 * (0.03 * w) ** 2))[..., None]
            self.sky = self.sky * (1 - glow) + np.array([255, 240, 225]) * glow
        self.horizon = np.asarray(self.look.sky_horizon, np.float32)

    def render(self, x: float, y: float, yaw: float, cars: list[CarPose] | tuple[CarPose, ...] = ()) -> np.ndarray:
        c, s = math.cos(yaw), math.sin(yaw)
        wx = x + c * self.gx - s * self.gy
        wy = y + s * self.gx + c * self.gy
        col = ((wx - self.x0) / self.res).astype(np.int32)
        row = ((wy - self.y0) / self.res).astype(np.int32)
        th, tw = self.tex.shape[:2]
        inside = self.ground & (col >= 0) & (col < tw) & (row >= 0) & (row < th)
        out = self.sky.copy()
        ground = self.tex[np.clip(row, 0, th - 1), np.clip(col, 0, tw - 1)].astype(np.float32)
        ground = ground * (1 - self.haze) + self.horizon * self.haze
        out[inside] = ground[inside]
        frame = np.clip(out, 0, 255).astype(np.uint8)
        visible = []
        for car in cars:
            dx, dy = car.x - x, car.y - y
            ahead, left = c * dx + s * dy, -s * dx + c * dy
            if 0.15 < ahead < self.max_dist and abs(left) < ahead * 1.5 + 1:
                visible.append((ahead, left, car.yaw - yaw, car.colour))
        for ahead, left, rel_yaw, colour in sorted(visible, reverse=True):
            self._draw_car(frame, ahead, left, rel_yaw, colour)
        return frame

    def _project(self, pts: np.ndarray) -> np.ndarray | None:
        """Ego-frame points (ahead, left, up from the ground) to pixel (column, row)."""
        p = math.radians(self.pitch_deg)
        z = pts[:, 2] - self.cam_height
        depth = pts[:, 0] * math.cos(p) - z * math.sin(p)
        if np.any(depth < 0.05):
            return None
        u = self.f * (-pts[:, 1]) / depth
        v = self.f * (-pts[:, 0] * math.sin(p) - z * math.cos(p)) / depth
        return np.stack([u + self.width / 2 - 0.5, v + self.height / 2 - 0.5], 1)

    def _draw_car(self, frame: np.ndarray, ahead: float, left: float, rel_yaw: float, colour) -> None:
        c, s = math.cos(rel_yaw), math.sin(rel_yaw)

        def box(lon0, lon1, lat0, lat1, z0, z1):
            corners = [(a, b, z) for z in (z0, z1) for a, b in ((lon0, lat0), (lon1, lat0), (lon1, lat1), (lon0, lat1))]
            return np.array([(ahead + c * a - s * b, left + s * a + c * b, z) for a, b, z in corners])

        half_l, half_w = CAR_LENGTH_M / 2, CAR_WIDTH_M / 2
        parts = [
            (box(-half_l * 0.9, half_l * 0.9, -half_w * 0.55, half_w * 0.55, 0.02, CAR_HEIGHT_M * 0.8), colour),
            (box(-half_l, -half_l * 0.8, -half_w * 0.75, half_w * 0.75, 0.085, CAR_HEIGHT_M * 1.1), colour),
            (box(half_l * 0.8, half_l, -half_w * 0.85, half_w * 0.85, 0.01, 0.03), colour),
        ]
        for lon in (-half_l * 0.6, half_l * 0.55):
            for side in (-1, 1):
                lat = side * half_w * 0.8
                parts.append((box(lon - 0.05, lon + 0.05, lat - 0.035, lat + 0.035, 0.0, 0.065), (20, 20, 20)))
        for corners, part_colour in sorted(parts, key=lambda part: -float(np.hypot(*part[0][:, :2].mean(0)))):
            pixels = self._project(corners)
            if pixels is None:
                continue
            hull = cv2.convexHull(np.rint(pixels * 16).astype(np.int32))
            shade = tuple(int(v) for v in part_colour)
            cv2.fillConvexPoly(frame, hull, shade, cv2.LINE_AA, 4)
