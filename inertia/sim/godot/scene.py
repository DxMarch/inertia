"""Scene description for the Godot camera: track meshes, scenery and the episode's look.

Everything here is NumPy, so it can be tested without Godot. Map coordinates
(x, y) become Godot's (x, height, -y). Surfaces are triangle lists with a UV
per vertex: u is distance along the lap (for kerb stripes), v the lateral offset.

Two styles:

- `dataset` matches the garage dataset's Godot frames: road, painted edge
  lines, a narrow dark verge and flat ground; no kerbs, runoff or scenery. The
  time-trial camera there only receives the centreline and widths
  (`open_camera(centerline_widths, config)`).
- `race` adds what the race server shows: runoff surfaces and red-and-white
  kerbs from the circuit's runoff map, barriers, catch fences, grandstands and
  trees.
"""

import colorsys
import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from simulation.grand_prix.runoff import RunoffMap

RGB = tuple[int, int, int]
STYLES = ("dataset", "race")

SURFACE_COLOURS: dict[str, RGB] = {
    "asphalt": (88, 86, 90),
    "concrete": (150, 150, 146),
    "bonded_gravel": (150, 130, 105),
    "gravel": (196, 178, 140),
}
KERBS = ("flat", "sawtooth", "sausage")
KERB_STRIPE_M = 0.08  # about 0.5 m real at WIDTH_SCALE
BARRIERS: dict[str, tuple[float, RGB, RGB]] = {  # height (m), colour, stripe colour
    "armco": (0.12, (170, 172, 176), (130, 132, 136)),
    "concrete": (0.16, (196, 196, 190), (196, 196, 190)),
    "tyres": (0.12, (30, 30, 32), (200, 200, 200)),
    "tecpro": (0.14, (40, 80, 170), (200, 40, 40)),
    "safer": (0.16, (215, 215, 215), (215, 215, 215)),
}


@dataclass(frozen=True)
class Look:
    """One episode's appearance. The server draws it from the camera seed."""

    tarmac: RGB
    ground: RGB
    line: RGB
    verge: RGB
    sky_top: RGB
    sky_horizon: RGB
    sun_colour: RGB
    sun_elevation_deg: float
    sun_azimuth_deg: float
    noise_seed: int
    tarmac_noise: float = 0.05  # peak deviation in sRGB units of 1
    ground_noise: float = 0.03
    noise_tile_m: float = 1.2
    noise_octaves: int = 2
    line_m: float = 0.055  # painted line, inside the track edge
    verge_m: float = 0.025  # flat tarmac strip outside the edge
    ground_noise_tile_m: float = 6.0
    kerb_red: RGB = (200, 40, 40)
    kerb_white: RGB = (235, 235, 230)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def look_from_seed(camera_seed: int) -> Look:
    """A look sampled from the ranges measured on the Godot dataset (docs/DATA.md#godot-palettes)."""
    rng = np.random.default_rng([camera_seed, 0x60D07])

    def colour(low: RGB, high: RGB) -> RGB:
        r, g, b = (int(rng.integers(lo, hi + 1)) for lo, hi in zip(low, high, strict=True))
        return (r, g, b)

    green = int(rng.integers(80, 116))
    tarmac = (green + int(rng.integers(-3, 18)), green, green + int(rng.integers(-12, 16)))
    hue = float(rng.uniform(25, 105))
    red, green_, blue = colorsys.hsv_to_rgb(hue / 360, rng.uniform(0.3, 0.55), rng.uniform(120, 175) / 255)
    sun = [(255, 200, 200), (255, 250, 200), (255, 255, 255), (255, 225, 190)][int(rng.integers(0, 4))]
    return Look(
        tarmac=tarmac,
        ground=(int(red * 255), int(green_ * 255), int(blue * 255)),
        line=colour((195, 180, 165), (235, 215, 200)),
        verge=_scale(tarmac, 1.08),
        sky_top=colour((60, 105, 165), (90, 125, 185)),
        sky_horizon=colour((150, 168, 198), (168, 185, 212)),
        sun_colour=sun,
        sun_elevation_deg=float(rng.uniform(20, 45)),
        sun_azimuth_deg=float(rng.uniform(0, 360)),
        noise_seed=int(rng.integers(0, 2**31 - 1)),
        tarmac_noise=float(rng.uniform(0.045, 0.07)),
        ground_noise=float(rng.uniform(0.02, 0.04)),
    )


@dataclass
class Surface:
    name: str
    positions: np.ndarray  # (n, 3) float32, Godot coordinates
    uv: np.ndarray  # (n, 2) float32
    colour: RGB
    stripe_colour: RGB | None = None
    stripe_m: float = 0.0
    noise: dict[str, Any] | None = None

    def header(self) -> dict[str, Any]:
        header: dict[str, Any] = {"name": self.name, "vertices": len(self.positions), "colour": list(self.colour)}
        if self.stripe_colour is not None:
            header["stripe_colour"] = list(self.stripe_colour)
            header["stripe_m"] = self.stripe_m
        if self.noise is not None:
            header["noise"] = self.noise
        return header


@dataclass
class Props:
    kind: str
    instances: np.ndarray  # (n, 4) float32: x, y (map), yaw, scale
    colour: RGB
    colour_b: RGB = (90, 70, 50)

    def header(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "instances": len(self.instances),
            "colour": list(self.colour),
            "colour_b": list(self.colour_b),
        }


@dataclass
class Scene:
    surfaces: list[Surface] = field(default_factory=list)
    props: list[Props] = field(default_factory=list)

    def payload(self) -> bytes:
        parts = []
        for surface in self.surfaces:
            parts += [surface.positions.astype("<f4").tobytes(), surface.uv.astype("<f4").tobytes()]
        parts += [props.instances.astype("<f4").tobytes() for props in self.props]
        return b"".join(parts)


def normals(points: np.ndarray) -> np.ndarray:
    """Left-pointing unit normals averaged over neighbouring segments, as `RunoffMap.rasterize`."""
    tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    unit: np.ndarray = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    return unit


def stations(points: np.ndarray) -> np.ndarray:
    """Distance along the loop at each point, plus the full length at the end."""
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    along: np.ndarray = np.r_[0.0, np.cumsum(lengths)]
    return along


def _scale(rgb: RGB, factor: float) -> RGB:
    r, g, b = (int(min(255, c * factor)) for c in rgb)
    return (r, g, b)


def _to_godot(xy: np.ndarray, height: float | np.ndarray) -> np.ndarray:
    height = np.broadcast_to(np.asarray(height, dtype=np.float64), xy.shape[:-1])
    return np.stack((xy[..., 0], height, -xy[..., 1]), axis=-1)


def strip(
    points: np.ndarray,
    normal: np.ndarray,
    inner: np.ndarray,
    outer: np.ndarray,
    height: float,
    mask: np.ndarray | None = None,
    along: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Quads between signed lateral offsets `inner` and `outer` (left positive) on each
    segment i → i+1 of the closed loop, optionally only where `mask[i]`. Offsets are
    per point, or per segment as (n, 2) arrays (start, end)."""
    n = len(points)
    j = (np.arange(n) + 1) % n
    s = stations(points) if along is None else along

    def ends(offset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        offset = np.asarray(offset, dtype=np.float64)
        if offset.ndim == 2:
            return offset[:, 0], offset[:, 1]
        offset = np.broadcast_to(offset, (n,))
        return offset, offset[j]

    (a0, a1), (b0, b1) = ends(inner), ends(outer)
    keep = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    idx = np.nonzero(keep)[0]
    jdx = j[idx]
    p_ia = points[idx] + normal[idx] * a0[idx, None]
    p_ib = points[idx] + normal[idx] * b0[idx, None]
    p_ja = points[jdx] + normal[jdx] * a1[idx, None]
    p_jb = points[jdx] + normal[jdx] * b1[idx, None]
    quads = np.stack((p_ia, p_ib, p_jb, p_ia, p_jb, p_ja), axis=1).reshape(-1, 2)
    u0, u1 = s[idx], s[idx + 1]
    uv = np.stack(
        (
            np.stack((u0, a0[idx]), 1),
            np.stack((u0, b0[idx]), 1),
            np.stack((u1, b1[idx]), 1),
            np.stack((u0, a0[idx]), 1),
            np.stack((u1, b1[idx]), 1),
            np.stack((u1, a1[idx]), 1),
        ),
        axis=1,
    ).reshape(-1, 2)
    return _to_godot(quads, height).astype(np.float32), uv.astype(np.float32)


def wall(
    points: np.ndarray,
    normal: np.ndarray,
    offset: np.ndarray,
    height: float,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vertical quads at per-segment lateral `offset` (n, 2) on segments where `mask`."""
    n = len(points)
    j = (np.arange(n) + 1) % n
    s = stations(points)
    idx = np.nonzero(mask)[0]
    jdx = j[idx]
    a = points[idx] + normal[idx] * offset[idx, 0, None]
    b = points[jdx] + normal[jdx] * offset[idx, 1, None]
    low_a, high_a, low_b, high_b = _to_godot(a, 0.0), _to_godot(a, height), _to_godot(b, 0.0), _to_godot(b, height)
    quads = np.stack((low_a, high_a, high_b, low_a, high_b, low_b), axis=1).reshape(-1, 3)
    u0, u1 = s[idx], s[idx + 1]
    zero, top = np.zeros_like(u0), np.full_like(u0, height)
    uv = np.stack(
        (
            np.stack((u0, zero), 1),
            np.stack((u0, top), 1),
            np.stack((u1, top), 1),
            np.stack((u0, zero), 1),
            np.stack((u1, top), 1),
            np.stack((u1, zero), 1),
        ),
        axis=1,
    ).reshape(-1, 2)
    return quads.astype(np.float32), uv.astype(np.float32)


# Heights keep coplanar layers apart; everything else is flat at 0.
GROUND_Y, RUNOFF_Y, ROAD_Y = -0.004, 0.0, 0.002


def build(
    centerline: np.ndarray,
    look: Look,
    style: str = "race",
    runoff: RunoffMap | None = None,
    scenery_seed: int = 0,
    pit_lane: Any = None,
) -> Scene:
    """Meshes and props for a circuit. `race` style needs the circuit's `RunoffMap`;
    `pit_lane` (an `inertia.sim.pit.PitLane`) adds the lane, pit wall and garages."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}")
    if style == "race" and runoff is None:
        raise ValueError("the race style needs the circuit's runoff map")
    points = np.asarray(centerline[:, :2], dtype=np.float64)
    right, left = centerline[:, 2], centerline[:, 3]
    normal = normals(points)
    scene = Scene()
    noise = {"seed": look.noise_seed, "tile_m": look.noise_tile_m, "octaves": look.noise_octaves}

    # Ground: one large quad under everything.
    margin = 400.0
    lo, hi = points.min(axis=0) - margin, points.max(axis=0) + margin
    corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    scene.surfaces.append(
        Surface(
            "ground",
            _to_godot(corners, GROUND_Y).astype(np.float32),
            corners.astype(np.float32),
            look.ground,
            noise=_ground_noise(look),
        )
    )

    paint = look.line_m
    road = strip(points, normal, -(right - paint), left - paint, ROAD_Y)
    scene.surfaces.append(Surface("road", *road, look.tarmac, noise={**noise, "strength": look.tarmac_noise}))
    lines = [strip(points, normal, -right, -(right - paint), ROAD_Y), strip(points, normal, left - paint, left, ROAD_Y)]
    scene.surfaces.append(Surface("line", *_join(lines), look.line))

    if pit_lane is not None:
        _add_pit(scene, pit_lane, look)

    if style == "dataset":
        verges = [
            strip(points, normal, -(right + look.verge_m), -right, RUNOFF_Y),
            strip(points, normal, left, left + look.verge_m, RUNOFF_Y),
        ]
        scene.surfaces.append(Surface("verge", *_join(verges), look.verge))
        return scene

    assert runoff is not None
    _add_runoff(scene, points, normal, right, left, runoff, look, noise)
    # Start/finish line across the track at the first centreline point.
    tangent = (points[1] - points[0]) / np.linalg.norm(points[1] - points[0])
    r0, l0 = points[0] - normal[0] * right[0], points[0] + normal[0] * left[0]
    quad = np.array([r0, l0, l0 + tangent * 0.06, r0, l0 + tangent * 0.06, r0 + tangent * 0.06])
    scene.surfaces.append(
        Surface(
            "start", _to_godot(quad, ROAD_Y + 0.0005).astype(np.float32), np.zeros((6, 2), np.float32), (240, 240, 240)
        )
    )
    props = scenery(points, normal, right, left, runoff, np.random.default_rng([scenery_seed, 0x5CE7E]))
    if pit_lane is not None:
        props = [
            _away_from(p, pit_lane.points, pit_lane.width_m / 2 + (0.15 if p.kind == "fence" else 1.2)) for p in props
        ]
        props.append(_garages(pit_lane))
    scene.props.extend(p for p in props if len(p.instances))
    return scene


def _open_strip(a: np.ndarray, b: np.ndarray, height: float) -> tuple[np.ndarray, np.ndarray]:
    """Quads between two open polylines of equal length."""
    quads = np.stack((a[:-1], b[:-1], b[1:], a[:-1], b[1:], a[1:]), axis=1).reshape(-1, 2)
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    u = np.stack((along[:-1], along[:-1], along[1:], along[:-1], along[1:], along[1:]), axis=1).reshape(-1)
    v = np.tile([0.0, 1.0, 1.0, 0.0, 1.0, 0.0], len(a) - 1)
    return _to_godot(quads, height).astype(np.float32), np.column_stack((u, v)).astype(np.float32)


def _add_pit(scene: Scene, lane: Any, look: Look) -> None:
    """Lane tarmac with white edge lines, and a pit wall where the lane runs beside the track."""
    left, right = lane.edges()
    tangent = np.gradient(lane.points, axis=0)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    line = 0.03
    scene.surfaces.append(
        Surface(
            "pit-lane", *_open_strip(left - normal * line, right + normal * line, ROAD_Y), _scale(look.tarmac, 0.95)
        )
    )
    lines = [_open_strip(left, left - normal * line, ROAD_Y), _open_strip(right + normal * line, right, ROAD_Y)]
    scene.surfaces.append(Surface("pit-line", *_join(lines), (235, 235, 235)))
    # The wall stands between the track and the lane, on the lane's track side.
    side = float(np.sign(np.median(lane.lateral)))
    full = np.abs(lane.lateral) >= np.abs(lane.lateral).max() - 0.02
    track_side = left if side < 0 else right
    outward = normal if side < 0 else -normal
    wall = track_side + outward * 0.15
    ends = np.nonzero(full)[0]
    wall = wall[ends[0] : ends[-1] + 1]
    bottom, top = _to_godot(wall, 0.0), _to_godot(wall, 0.12)
    quads = np.stack((bottom[:-1], top[:-1], top[1:], bottom[:-1], top[1:], bottom[1:]), axis=1).reshape(-1, 3)
    uv = np.zeros((len(quads), 2), np.float32)
    scene.surfaces.append(Surface("pit-wall", quads.astype(np.float32), uv, (205, 205, 200)))


def _away_from(props: "Props", points: np.ndarray, distance: float) -> "Props":
    if not len(props.instances):
        return props
    d = np.linalg.norm(props.instances[:, None, :2] - points[None, :, :], axis=2).min(axis=1)
    return Props(props.kind, props.instances[d > distance], props.colour, props.colour_b)


def _garages(lane: Any) -> "Props":
    """A row of garages beside the lane's straight part, facing it."""
    left, right = lane.edges()
    side = float(np.sign(np.median(lane.lateral)))
    outer = right if side < 0 else left
    tangent = np.gradient(lane.points, axis=0)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    full = np.nonzero(np.abs(lane.lateral) >= np.abs(lane.lateral).max() - 0.02)[0]
    index = full[:: max(1, int(round(1.1 / 0.1)))]
    xy = outer[index] + (normal[index] * side * 0.65)
    yaw = np.arctan2(tangent[index, 1], tangent[index, 0])
    instances = np.column_stack((xy, yaw, np.full(len(xy), 1.0))).astype(np.float32)
    return Props("garage", instances, (225, 225, 228), (40, 42, 48))


def _ground_noise(look: Look) -> dict[str, Any]:
    return {
        "seed": look.noise_seed + 1,
        "tile_m": look.ground_noise_tile_m,
        "octaves": look.noise_octaves,
        "strength": look.ground_noise,
    }


def _join(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    return np.concatenate([p for p, _ in parts]), np.concatenate([u for _, u in parts])


def _add_runoff(
    scene: Scene,
    points: np.ndarray,
    normal: np.ndarray,
    right: np.ndarray,
    left: np.ndarray,
    runoff: RunoffMap,
    look: Look,
    noise: dict[str, Any],
) -> None:
    """Runoff bands (kerbs, asphalt, gravel, grass…) and the barrier behind them, per side."""
    n = len(points)
    j = (np.arange(n) + 1) % n
    by_surface: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    by_barrier: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for side, (edge, sign) in enumerate(((right, -1.0), (left, 1.0))):
        profiles = runoff.edges[:, side]
        start = np.stack((edge, edge[j]), 1)  # band starts at each segment's two ends
        reach = start.copy()
        for index in np.unique(profiles):
            profile = runoff.profiles[index]
            mask = profiles == index
            offset = start.copy()
            for surface, width in profile.bands:
                outer = offset + width
                quad = strip(points, normal, sign * offset, sign * outer, RUNOFF_Y, mask=mask)
                by_surface.setdefault(surface, []).append(quad)
                offset = outer
            reach[mask] = offset[mask]
            by_barrier.setdefault(profile.barrier, []).append(
                wall(points, normal, sign * reach, BARRIERS[profile.barrier][0], mask)
            )

    for surface, parts in by_surface.items():
        if surface == "grass":
            scene.surfaces.append(Surface("grass", *_join(parts), _scale(look.ground, 1.06), noise=_ground_noise(look)))
        elif surface in KERBS:
            scene.surfaces.append(Surface(surface, *_join(parts), look.kerb_white, look.kerb_red, KERB_STRIPE_M))
        else:
            tint = look.tarmac if surface == "asphalt" else SURFACE_COLOURS[surface]
            colour = _scale(tint, 0.92 if surface == "asphalt" else 1.0)
            scene.surfaces.append(
                Surface(surface, *_join(parts), colour, noise={**noise, "strength": look.tarmac_noise})
            )
    for barrier, parts in by_barrier.items():
        _, colour, stripe = BARRIERS[barrier]
        scene.surfaces.append(
            Surface(f"barrier-{barrier}", *_join(parts), colour, stripe, 0.12 if stripe != colour else 0.0)
        )


def _clear_of_track(candidates: np.ndarray, points: np.ndarray, clearance: np.ndarray) -> np.ndarray:
    """Whether each candidate is further than `clearance` (per centreline point) from every centreline point."""
    keep = np.ones(len(candidates), dtype=bool)
    for start in range(0, len(candidates), 256):
        chunk = candidates[start : start + 256]
        distance = np.linalg.norm(chunk[:, None, :] - points[None, :, :], axis=2)
        keep[start : start + 256] = np.all(distance > clearance[None, :], axis=1)
    return keep


def scenery(
    points: np.ndarray,
    normal: np.ndarray,
    right: np.ndarray,
    left: np.ndarray,
    runoff: RunoffMap,
    rng: np.random.Generator,
) -> list[Props]:
    """Catch fences behind the barriers, grandstands on straights, and trees further out."""
    s = stations(points)
    length = s[-1]
    reach = np.stack((right, left), 1) + runoff.reach  # barrier offset per point and side
    clearance = np.max(reach, axis=1) + 0.25
    heading = np.arctan2(*(np.roll(points, -1, axis=0) - points).T[::-1])
    curvature = np.abs(np.angle(np.exp(1j * (np.roll(heading, -1) - heading)))) / np.maximum(np.diff(s), 1e-6)
    props: list[Props] = []

    def place(step_m: float, beyond: float, jitter: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        along = np.arange(rng.uniform(0, step_m), length, step_m)
        index = np.minimum(np.searchsorted(s, along, side="right") - 1, len(points) - 1)
        side = rng.integers(0, 2, len(along))
        sign = np.where(side == 1, 1.0, -1.0)
        offset = reach[index, side] + beyond + rng.uniform(0, jitter, len(along))
        xy = points[index] + normal[index] * (sign * offset)[:, None]
        return xy, index, sign

    # Catch fences: panels along both barriers, broken where the track comes close.
    fence_along = np.arange(0, length, 0.3)
    index = np.minimum(np.searchsorted(s, fence_along, side="right") - 1, len(points) - 1)
    for side_sign, side in ((-1.0, 0), (1.0, 1)):
        xy = points[index] + normal[index] * (side_sign * (reach[index, side] + 0.05))[:, None]
        keep = _clear_of_track(xy, points, clearance - 0.2) & (rng.random(len(xy)) < 0.8)
        yaw = heading[index]
        instances = np.column_stack((xy, yaw, np.full(len(xy), 0.3)))[keep]
        props.append(Props("fence", instances.astype(np.float32), (70, 74, 72)))

    # Grandstands face the track on straights.
    xy, index, sign = place(9.0, 0.6, 0.6)
    keep = (curvature[index] < 0.05) & _clear_of_track(xy, points, clearance + 0.4) & (rng.random(len(xy)) < 0.5)
    yaw = heading[index] + np.where(sign > 0, 0.0, math.pi)
    colours = [(150, 40, 40), (40, 70, 150), (200, 200, 200), (60, 120, 60)]
    colour = colours[int(rng.integers(0, len(colours)))]
    props.append(
        Props(
            "stand",
            np.column_stack((xy, yaw, rng.uniform(1.2, 2.0, len(xy))))[keep].astype(np.float32),
            colour,
            (210, 210, 210),
        )
    )

    # Trees: clusters further out.
    for kind, crown in (("tree", (60, 105, 50)), ("pine", (45, 85, 45))):
        xy, index, sign = place(1.2, 1.0, 12.0)
        keep = _clear_of_track(xy, points, clearance + 0.5) & (rng.random(len(xy)) < 0.6)
        instances = np.column_stack((xy, rng.uniform(0, math.tau, len(xy)), rng.uniform(1.5, 3.0, len(xy))))
        props.append(Props(kind, instances[keep].astype(np.float32), crown, (90, 70, 50)))
    return [p for p in props if len(p.instances)]
