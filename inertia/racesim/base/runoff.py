"""Deterministic circuit edge profiles for the planar F1TENTH maps."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from .circuits import EVENT_TRACKS, TRACKS_ROOT

WIDTH_SCALE = 0.31 / 2.0
LEGACY_WIDTH_SCALE = 0.20
# Grip multiplier, rolling deceleration (m/s²), and speed-proportional drag (1/s).
SURFACES = {
    "flat": (0.88, 0.12, 0.02),
    "sawtooth": (0.76, 0.65, 0.04),
    "sausage": (0.53, 2.0, 0.12),
    "asphalt": (0.98, 0.04, 0.0),
    "concrete": (0.90, 0.10, 0.01),
    "bonded_gravel": (0.82, 0.25, 0.025),
    "gravel": (0.36, 3.8, 0.55),
    "grass": (0.46, 1.2, 0.28),
}
BARRIER_DAMAGE_PCT = {"armco": 100, "concrete": 100, "tyres": 100, "tecpro": 72, "safer": 72}
PAINT = (0.92, 0.0, 0.0)
ROAD = (1.0, 0.0, 0.0)
F1TENTH_WHEELS = {"lf": 0.15875, "lr": 0.17145, "width": 0.31}


def wheel_coordinates(station, lateral, yaw, tx, ty, params):
    c, s = math.cos(yaw), math.sin(yaw)
    cos_delta, sin_delta = c * tx + s * ty, s * tx - c * ty
    for axle in (params["lf"], -params["lr"]):
        for wheel in (-params["width"] / 2, params["width"] / 2):
            yield (station + axle * cos_delta - wheel * sin_delta,
                   lateral + axle * sin_delta + wheel * cos_delta)


def wheel_track_excesses(x, y, yaw, project, width_at, params=F1TENTH_WHEELS):
    left_excess, right_excess = math.inf, math.inf
    for wheel_x, wheel_y in wheel_coordinates(x, y, yaw, 1.0, 0.0, params):
        wheel_station, wheel_lateral = project(wheel_x, wheel_y)
        right, left = width_at(wheel_station)
        left_excess = min(left_excess, wheel_lateral - left)
        right_excess = min(right_excess, -wheel_lateral - right)
    return float(left_excess), float(right_excess)


@dataclass(frozen=True)
class EdgeProfile:
    bands: tuple[tuple[str, float], ...]
    barrier: str

    @classmethod
    def read(cls, data: dict, width_scale: float, scale: float):
        if ("bands" in data) == ("bands_m" in data):
            raise ValueError(f"provide either ordered bands or bands_m: {data}")
        if "bands" in data:
            bands = data["bands"]
        else:
            widths = data["bands_m"]
            if widths.keys() - SURFACES.keys():
                raise ValueError(f"unknown runoff surface: {data}")
            bands = [(surface, widths[surface]) for surface in SURFACES if surface in widths]
        barrier = data["barrier"]
        if (not bands or barrier not in BARRIER_DAMAGE_PCT
                or not all(surface in SURFACES and math.isfinite(width) and width > 0
                           for surface, width in bands)):
            raise ValueError(f"invalid runoff edge profile: {data}")
        return cls(tuple((surface, width * width_scale * scale) for surface, width in bands), barrier)


class RunoffMap:
    def __init__(self, centerline: np.ndarray, path: Path, scale: float = 1.0):
        self.points = centerline[:, :2]
        self.widths = centerline[:, 2:]
        self.min_width = self.widths.min()
        self.vectors = np.roll(self.points, -1, axis=0) - self.points
        self.lengths = np.linalg.norm(self.vectors, axis=1)
        self.tangents = self.vectors / self.lengths[:, None]
        self.stations = np.r_[0, np.cumsum(self.lengths)]
        self.length = self.stations[-1]
        data = json.loads(path.read_text(encoding="utf-8"))
        width_scale = data.get("width_scale")
        if "width_scale" not in data:
            directory = path.resolve().parent
            bundled = directory.parent == TRACKS_ROOT.resolve() and directory.name in EVENT_TRACKS
            width_scale = WIDTH_SCALE if bundled else LEGACY_WIDTH_SCALE
        if type(width_scale) not in (int, float) or not math.isfinite(width_scale) or width_scale <= 0:
            raise ValueError("runoff width_scale must be a finite positive number")
        self.width_scale = width_scale
        self.paint_width = 0.20 * width_scale * scale
        default = EdgeProfile.read(data["default"], width_scale, scale)
        self.profiles = [default]
        self.edges = np.zeros((len(centerline), 2), dtype=int)
        self.banking = np.zeros(len(centerline))
        banked = np.zeros(len(centerline), dtype=bool)
        fractions = self.stations[:-1] / self.length
        for section in data["sections"]:
            start, end = section["start"], section["end"]
            if not (0 <= start < 1 and 0 < end <= 1 and start != end):
                raise ValueError(f"invalid runoff section: {section['name']}")
            mask = ((start <= fractions) & (fractions < end) if start < end
                    else (start <= fractions) | (fractions < end))
            if "banking_deg" in section:
                banking = section["banking_deg"]
                if not isinstance(banking, (int, float)) or not 0 <= banking <= 45 or np.any(banked[mask]):
                    raise ValueError(f"invalid or overlapping banking: {section['name']}")
                self.banking[mask] = math.radians(banking)
                banked[mask] = True
            for side, key in enumerate(("right", "left")):
                if key not in section:
                    continue
                if np.any(self.edges[mask, side]):
                    raise ValueError(f"overlapping runoff sections on {key}: {section['name']}")
                self.edges[mask, side] = len(self.profiles)
                self.profiles.append(EdgeProfile.read(section[key], width_scale, scale))
        self.band_ends = [np.cumsum([width for _, width in profile.bands]) for profile in self.profiles]
        self.reach = np.asarray([ends[-1] for ends in self.band_ends])[self.edges]
        self.barrier_damage_pct: np.ndarray | None = None

    def rasterize(self, track) -> None:
        from PIL import Image, ImageDraw

        spec = track.spec
        resolution = spec.resolution
        orig = np.asarray(spec.origin[:2])
        angle = spec.origin[2]
        transform = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        tangent = self.vectors + np.roll(self.vectors, 1, axis=0)
        normal = tangent[:, ::-1] * [-1, 1] / np.linalg.norm(tangent, axis=1)[:, None]
        reach = self.widths + self.reach
        right = (self.points - normal * reach[:, :1] - orig) @ transform / resolution
        left = (self.points + normal * reach[:, 1:] - orig) @ transform / resolution
        bounds = np.concatenate((right, left))
        lower = np.minimum(np.floor(bounds.min(axis=0)).astype(int) - 2, 0)
        upper = np.maximum(np.ceil(bounds.max(axis=0)).astype(int) + 3, track.occupancy_map.shape[::-1])
        image = Image.new("L", tuple(upper - lower), 0)
        draw = ImageDraw.Draw(image)
        right = list(map(tuple, np.rint(right - lower).astype(int)))
        left = list(map(tuple, np.rint(left - lower).astype(int)))
        for i in range(len(right)):
            j = (i + 1) % len(right)
            draw.polygon((right[i], left[i], left[j], right[j]), fill=255)
        barriers = Image.new("L", image.size, 0)
        draw_barrier = ImageDraw.Draw(barriers)
        for side, boundary in enumerate((right, left)):
            for i, pixel in enumerate(boundary):
                j = (i + 1) % len(boundary)
                profile = self.profiles[self.edges[i, side]]
                draw_barrier.line((pixel, boundary[j]), fill=BARRIER_DAMAGE_PCT[profile.barrier])
            draw.line([*boundary, boundary[0]], fill=0)
        road_right = list(map(tuple, np.rint((self.points - normal * self.widths[:, :1] - orig)
                                            @ transform / resolution - lower).astype(int)))
        road_left = list(map(tuple, np.rint((self.points + normal * self.widths[:, 1:] - orig)
                                           @ transform / resolution - lower).astype(int)))
        for i in range(len(road_right)):
            j = (i + 1) % len(road_right)
            draw.polygon((road_right[i], road_left[i], road_left[j], road_right[j]), fill=255)
        spec.origin = (*map(float, orig + lower @ transform.T * resolution), angle)
        track.occupancy_map = np.asarray(image, dtype=np.float32).copy()
        self.barrier_damage_pct = np.asarray(barriers)

    def broadcast(self) -> dict:
        return {
            "width_scale": self.width_scale,
            "profiles": [
                {"bands": [list(band) for band in profile.bands], "barrier": profile.barrier}
                for profile in self.profiles
            ],
            "edges": self.edges.tolist(),
        }

    def surface_at(self, station: float, lateral: float) -> tuple[float, float, float]:
        station %= self.length
        i = int(np.searchsorted(self.stations, station, side="right")) - 1
        j = (i + 1) % len(self.points)
        t = (station - self.stations[i]) / self.lengths[i]
        side = int(lateral >= 0)
        excess = abs(lateral) - ((1 - t) * self.widths[i, side] + t * self.widths[j, side])
        if excess < -self.paint_width:
            return ROAD
        if excess <= 0:
            return PAINT
        profile = self.edges[i, side]
        ends = self.band_ends[profile]
        reach = (1 - t) * self.reach[i, side] + t * self.reach[j, side]
        band = min(len(ends) - 1, int(np.searchsorted(ends, excess * ends[-1] / reach, side="right")))
        return SURFACES[self.profiles[profile].bands[band][0]]

    def _project(self, x: float, y: float) -> tuple[int, float, float]:
        off = [x, y] - self.points
        t = np.clip(np.einsum("ij,ij->i", off, self.tangents), 0, self.lengths)
        residual = off - self.tangents * t[:, None]
        segment = int(np.argmin(np.einsum("ij,ij->i", residual, residual)))
        tx, ty = self.tangents[segment]
        return segment, self.stations[segment] + t[segment], float(residual[segment] @ [-ty, tx])

    def install(self, env, *, pit_lane=lambda: None) -> None:
        for agent in env.unwrapped.sim.agents:
            agent.update_pose = self._surface_update(agent, pit_lane)

    def _surface_update(self, agent, pit_lane):
        update_pose = agent.update_pose
        occupancy = agent.scan_simulator.map_img

        def update(steer, target):
            lane = pit_lane()
            if lane is None and agent.scan_simulator.map_img is not occupancy:
                return update_pose(steer, target)
            x, y, _, _, yaw = agent.state[:5]
            segment, station, lateral = self._project(x, y)
            params = agent.params
            if lane is not None and lane.track_start_m <= station <= lane.track_end_m:
                distance, offset = lane.project(x, y)
                if distance >= lane.entry_m and offset <= lane.width_m / 2:
                    return update_pose(steer, target)
            reach = math.hypot(max(params["lf"], params["lr"]), params["width"] / 2)
            banking = self.banking[segment]
            if abs(lateral) + reach < self.min_width - self.paint_width:
                if banking == 0:
                    return update_pose(steer, target)
                wheels = [ROAD] * 4
            else:
                tx, ty = self.tangents[segment]
                wheels = [
                    self.surface_at(wheel_station, wheel_lateral)
                    for wheel_station, wheel_lateral in wheel_coordinates(station, lateral, yaw, tx, ty, params)
                ]
            grip, rolling, drag = (math.fsum(values) / 4 for values in zip(*wheels))
            mu = params["mu"] * grip
            if banking > 0:
                # Gravity contributes to cornering on the banked road, not in the runoff.
                paved = sum(effect in (ROAD, PAINT) for effect in wheels) / len(wheels)
                mu += paved * (mu * (math.cos(banking) - 1) + math.sin(banking))
            agent.params = dict(params, mu=mu)
            try:
                scan = update_pose(steer, target)
            finally:
                agent.params = params
            speed = agent.state[3]
            agent.state[3] = math.copysign(max(0.0, abs(speed) - (rolling + drag * abs(speed)) * agent.time_step), speed)
            return scan

        return update
