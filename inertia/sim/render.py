# Texture layout and camera adapted from the organizers' public simulator:
# https://github.com/Zakee47/cognition-grand-prix-sim/blob/e91c1b4f0de0121402864c60c7b5cb87870888aa/src/simulation/grand_prix/pov.py

"""Track textures and palettes for the local ground-plane camera.

The public simulator's texture draws every circuit at its mean width and paints
all runoff as grass. This one follows the per-point widths the physics uses, can
paint runoff surfaces (asphalt, gravel, concrete) and takes a `Palette`, so the
local camera can approximate the competition's Godot look or be randomised for
training. `PovCamera` from the public simulator does the per-frame rendering.
"""

import colorsys
from dataclasses import asdict, dataclass, replace
from typing import Any

import cv2
import numpy as np
from simulation.grand_prix.pov import PovCamera
from simulation.grand_prix.runoff import RunoffMap

RGB = tuple[int, int, int]

# Texture classes, painted in this order (later classes cover earlier ones).
GROUND, RUNOFF_TARMAC, GRAVEL, CONCRETE, BARRIER, ROAD, KERB, LINE, START_DARK, START_LIGHT = range(10)
RUNOFF_CLASS = {
    "asphalt": RUNOFF_TARMAC,
    "concrete": CONCRETE,
    "flat": CONCRETE,
    "sawtooth": KERB,
    "sausage": KERB,
    "bonded_gravel": GRAVEL,
    "gravel": GRAVEL,
}


@dataclass(frozen=True)
class Palette:
    """Colours (RGB) and surface options for one look of the track."""

    name: str
    ground: RGB
    ground_noise: float
    tarmac: RGB
    tarmac_noise: float
    line: RGB
    kerb_a: RGB | None  # None draws no kerbs, like the Godot camera
    kerb_b: RGB
    sky_top: RGB
    sky_horizon: RGB
    runoff: bool = False  # paint runoff surfaces instead of plain ground
    runoff_tarmac: RGB = (96, 96, 100)
    gravel: RGB = (190, 170, 130)
    concrete: RGB = (150, 150, 150)
    barrier: RGB = (200, 200, 205)
    line_width_m: float = 0.06
    blur_px: float = 0.0  # Gaussian blur of the texture, in texels; softens edges like Godot's filtering
    mottle: float = 0.0  # std of low-frequency brightness blotches on tarmac and ground, like Godot's texture
    mottle_m: float = 0.5  # blotch size, metres

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Matches `simulation.grand_prix.pov.build_texture` defaults.
LOCAL = Palette(
    "local",
    ground=(48, 110, 52),
    ground_noise=14,
    tarmac=(72, 72, 78),
    tarmac_noise=10,
    line=(230, 230, 230),
    kerb_a=(200, 30, 30),
    kerb_b=(235, 235, 235),
    sky_top=(90, 140, 210),
    sky_horizon=(190, 210, 230),
)

# Fitted to the Godot dataset frames (docs/DATA.md#godot-palettes). Godot draws a
# random look per episode, not per circuit: these are the medians of the 68 distinct
# looks grouped by ground hue (ochre < 45° ≤ olive < 80° ≤ green). Texture: soft
# 0.09 m blotches (`mottle`) and little fine noise, no kerbs, a thin tinted edge line.
_GODOT = replace(
    LOCAL,
    name="godot",
    kerb_a=None,
    ground_noise=3,
    tarmac_noise=1,
    line_width_m=0.04,
    blur_px=0.75,
    mottle=5.5,
    mottle_m=0.09,
)
PALETTES = {
    "local": LOCAL,
    "godot-green": replace(
        _GODOT,
        name="godot-green",
        ground=(103, 126, 81),
        tarmac=(91, 86, 91),
        line=(200, 184, 172),
        sky_top=(74, 116, 178),
        sky_horizon=(154, 176, 206),
    ),
    "godot-olive": replace(
        _GODOT,
        name="godot-olive",
        ground=(126, 122, 82),
        tarmac=(99, 92, 92),
        line=(214, 188, 180),
        sky_top=(84, 121, 173),
        sky_horizon=(157, 177, 205),
    ),
    "godot-ochre": replace(
        _GODOT,
        name="godot-ochre",
        ground=(158, 120, 79),
        tarmac=(110, 96, 93),
        line=(224, 197, 178),
        sky_top=(82, 120, 172),
        sky_horizon=(154, 173, 204),
    ),
}


def palette(name: str, seed: int = 0) -> Palette:
    """A named palette, or `random` for a randomised one (deterministic in `seed`)."""
    if name == "random":
        return random_palette(np.random.default_rng([seed, 0xC0102]))
    try:
        return PALETTES[name]
    except KeyError:
        raise ValueError(f"palette must be one of {', '.join([*PALETTES, 'random'])}") from None


def random_palette(rng: np.random.Generator) -> Palette:
    """Domain randomisation around the measured Godot looks, plus kerbs and runoff.

    Ranges cover the Godot dataset's looks with some margin (docs/DATA.md#godot-palettes):
    tinted tarmac, ground hue from terracotta to green, tinted edge lines.
    """

    def colour(low: RGB, high: RGB) -> RGB:
        r, g, b = (int(rng.integers(lo, hi + 1)) for lo, hi in zip(low, high, strict=True))
        return (r, g, b)

    green = int(rng.integers(60, 121))
    tarmac = (green + int(rng.integers(-5, 23)), green, green + int(rng.integers(-25, 26)))
    hue = float(rng.uniform(15, 125))
    red, green_, blue = colorsys.hsv_to_rgb(hue / 360, rng.uniform(0.15, 0.6), rng.uniform(100, 185) / 255)
    ground = (int(red * 255), int(green_ * 255), int(blue * 255))
    family = "ochre" if hue < 45 else "olive" if hue < 80 else "green"
    kerbs = rng.random() < 0.3
    return Palette(
        f"random-{family}",
        ground=ground,
        ground_noise=float(rng.uniform(1, 12)),
        tarmac=tarmac,
        tarmac_noise=float(rng.uniform(0, 8)),
        line=colour((170, 160, 150), (250, 240, 225)),
        kerb_a=colour((170, 10, 10), (230, 60, 60)) if kerbs else None,
        kerb_b=colour((215, 215, 215), (245, 245, 245)),
        sky_top=colour((45, 100, 150), (120, 140, 195)),
        sky_horizon=colour((140, 160, 195), (175, 190, 215)),
        runoff=bool(rng.random() < 0.5),
        line_width_m=float(rng.uniform(0.03, 0.08)),
        blur_px=float(rng.uniform(0, 2.0)),
        mottle=float(rng.uniform(0, 8)),
        mottle_m=float(rng.uniform(0.05, 0.2)),
    )


def _normals(points: np.ndarray) -> np.ndarray:
    """Left-pointing unit normals, averaged over neighbouring segments (as `RunoffMap.rasterize`)."""
    tangent = (np.roll(points, -1, axis=0) - points) + (points - np.roll(points, 1, axis=0))
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    return np.column_stack([-tangent[:, 1], tangent[:, 0]]).astype(np.float64)


def _strip(points: np.ndarray, normals: np.ndarray, inner: np.ndarray, outer: np.ndarray) -> np.ndarray:
    """One quad per segment between lateral offsets `inner` and `outer` (metres, left positive)."""
    a = points + normals * inner[:, None]
    b = points + normals * outer[:, None]
    return np.stack([a, np.roll(a, -1, axis=0), np.roll(b, -1, axis=0), b], axis=1)


class TextureBuilder:
    """Rasterises a class map of the track once; `paint` colours it for any palette."""

    SHIFT = 2  # cv2.fillPoly sub-pixel bits

    def __init__(
        self, centerline: np.ndarray, runoff: RunoffMap | None = None, res: float = 0.025, margin: float = 8.0
    ) -> None:
        self.res = res
        points = centerline[:, :2].astype(np.float64)
        right, left = centerline[:, 2], centerline[:, 3]
        reach = runoff.reach if runoff is not None else np.zeros((len(points), 2))
        margin += float(reach.max())
        self.x0, self.y0 = float(points[:, 0].min() - margin), float(points[:, 1].min() - margin)
        width = int((points[:, 0].max() + margin - self.x0) / res)
        height = int((points[:, 1].max() + margin - self.y0) / res)
        normals = _normals(points)
        self.classes = np.full((height, width), GROUND, np.uint8)
        self.plain = np.full((height, width), GROUND, np.uint8)  # without runoff surfaces

        if runoff is not None:
            for side, sign, edge in ((0, -1.0, right), (1, 1.0, left)):
                for profile_index, profile in enumerate(runoff.profiles):
                    mask = runoff.edges[:, side] == profile_index
                    if not mask.any():
                        continue
                    start = 0.0
                    for surface, band in profile.bands:
                        target = RUNOFF_CLASS.get(surface)
                        if target is not None:
                            quads = _strip(points, normals, sign * (edge + start), sign * (edge + start + band))
                            self._fill(quads[mask], target, self.classes)
                        start += band
                    barrier = _strip(points, normals, sign * (edge + start), sign * (edge + start + 0.08))
                    self._fill(barrier[mask], BARRIER, self.classes)

        for class_map in (self.classes, self.plain):
            self._fill(_strip(points, normals, -right, left), ROAD, class_map)
        self.kerbs = [
            _strip(points, normals, sign * (edge - 0.18), sign * (edge + 0.12))
            for sign, edge in ((-1.0, right), (1.0, left))
        ]
        self.points, self.normals, self.right, self.left = points, normals, right, left

    def _pixels(self, quads: np.ndarray) -> list[np.ndarray]:
        scaled = (quads - [self.x0, self.y0]) / self.res * (1 << self.SHIFT)
        return list(np.rint(scaled).astype(np.int32))

    def _fill(self, quads: np.ndarray, value: int, target: np.ndarray) -> None:
        if len(quads):
            cv2.fillPoly(target, self._pixels(quads), value, lineType=cv2.LINE_8, shift=self.SHIFT)

    def paint(self, palette: Palette, seed: int = 0) -> tuple[np.ndarray, tuple[float, float, float]]:
        """RGB texture and its (x0, y0, res) origin, as `pov.build_texture` returns."""
        rng = np.random.default_rng(seed)
        classes = (self.classes if palette.runoff else self.plain).copy()
        if palette.kerb_a is not None:
            for quads in self.kerbs:
                self._fill(quads, KERB, classes)
        lines = [
            (edge - palette.line_width_m - 0.18, edge - 0.18)
            if palette.kerb_a is not None
            else (edge - palette.line_width_m - 0.06, edge - 0.06)
            for edge in (self.right, self.left)
        ]
        for sign, (inner, outer) in zip((-1.0, 1.0), lines, strict=True):
            self._fill(_strip(self.points, self.normals, sign * inner, sign * outer), LINE, classes)
        self._start_line(classes)

        colours = np.zeros((START_LIGHT + 1, 3), np.float32)
        colours[GROUND] = palette.ground
        colours[RUNOFF_TARMAC] = palette.runoff_tarmac
        colours[GRAVEL] = palette.gravel
        colours[CONCRETE] = palette.concrete
        colours[BARRIER] = palette.barrier
        colours[ROAD] = palette.tarmac
        colours[KERB] = palette.kerb_b
        colours[LINE] = palette.line
        colours[START_DARK] = (20, 20, 20)
        colours[START_LIGHT] = (240, 240, 240)
        scale = np.zeros(START_LIGHT + 1, np.float32)
        scale[[GROUND, GRAVEL]] = palette.ground_noise
        scale[[ROAD, RUNOFF_TARMAC]] = palette.tarmac_noise
        # One noise field for all channels keeps the noise grey, as in `pov.build_texture`.
        noise = rng.standard_normal(classes.shape, dtype=np.float32) * scale[classes]
        if palette.mottle > 0:
            mottled = np.isin(classes, (GROUND, GRAVEL, ROAD, RUNOFF_TARMAC))
            noise += (self._mottle(palette, rng) * mottled).astype(np.float32)
        stripes = None
        if palette.kerb_a is not None:
            rows, cols = np.nonzero(classes == KERB)
            red = (((rows + cols) * self.res / 0.5).astype(np.int64) % 2) == 0
            stripes = rows[red], cols[red]
        texture = np.empty((*classes.shape, 3), np.uint8)
        for channel in range(3):
            plane = colours[classes, channel] + noise
            if stripes is not None and palette.kerb_a is not None:
                plane[stripes] = palette.kerb_a[channel]
            if palette.blur_px > 0:
                plane = cv2.GaussianBlur(plane, (0, 0), palette.blur_px)
            texture[..., channel] = np.clip(plane, 0, 255)
        return texture, (self.x0, self.y0, self.res)

    def _mottle(self, palette: Palette, rng: np.random.Generator) -> np.ndarray:
        """Smooth noise with blotches about `mottle_m` across and std `mottle`, at texture size."""
        height, width = self.classes.shape
        cell = max(palette.mottle_m / self.res, 1.0)
        coarse = rng.standard_normal((int(height / cell) + 2, int(width / cell) + 2)).astype(np.float32)
        smooth = cv2.GaussianBlur(coarse, (0, 0), 0.7)
        field: np.ndarray = cv2.resize(smooth, (width, height), interpolation=cv2.INTER_CUBIC)
        return field * (palette.mottle / max(float(field.std()), 1e-6))

    def _start_line(self, classes: np.ndarray) -> None:
        x0, y0 = self.points[0]
        dx, dy = self.points[1] - self.points[0]
        norm = float(np.hypot(dx, dy))
        dx, dy = dx / norm, dy / norm
        half = min(self.right[0], self.left[0]) - 0.18
        reach = int((half + 0.5) / self.res)
        centre_row, centre_col = int((y0 - self.y0) / self.res), int((x0 - self.x0) / self.res)
        top, left = max(centre_row - reach, 0), max(centre_col - reach, 0)
        rows, cols = np.mgrid[top : centre_row + reach, left : centre_col + reach]
        px = cols * self.res + self.x0 - x0
        py = rows * self.res + self.y0 - y0
        along = px * dx + py * dy
        across = -px * dy + py * dx
        line = (np.abs(along) < 0.15) & (np.abs(across) < half)
        chequer = ((np.floor(along / 0.1) + np.floor(across / 0.1)) % 2) == 0
        window = classes[top : centre_row + reach, left : centre_col + reach]
        window[line & chequer] = START_DARK
        window[line & ~chequer] = START_LIGHT


def camera(
    texture: np.ndarray,
    origin: tuple[float, float, float],
    palette: Palette,
    width: int = 160,
    height: int = 120,
    supersample: int = 2,
) -> PovCamera:
    return PovCamera(
        texture,
        origin,
        width=width,
        height=height,
        supersample=supersample,
        sky_top=palette.sky_top,
        sky_horizon=palette.sky_horizon,
    )


LOOK_KEYS = ("sky_top", "sky_horizon", "road", "ground", "line")


def frame_looks(frames: np.ndarray, horizon: float = 0.42, step: int = 2) -> np.ndarray:
    """Per-frame colours (N×5×3 float, NaN where absent) in `LOOK_KEYS` order.

    Godot tints the tarmac (mauve, violet, brown, green-grey), so road isn't found
    by an R ≈ G ≈ B test. Below the horizon we split mid-brightness pixels into two
    colour clusters and call the one with less chroma (max − min channel) road,
    the other ground. Bright pixels well above the road's brightness are edge line.
    Frames whose two clusters are within 20 RGB units show only one surface; both
    road and ground are NaN for them. `step` subsamples pixels for speed.
    """
    frames = np.asarray(frames)
    if frames.ndim == 3:
        frames = frames[None]
    height = frames.shape[1]
    split = int(height * horizon)
    out = np.full((len(frames), len(LOOK_KEYS), 3), np.nan)
    for index, frame in enumerate(frames):
        out[index, 0] = np.median(frame[: max(1, height // 12), ::step].reshape(-1, 3), axis=0)
        out[index, 1] = np.median(frame[max(0, split - 8) : max(1, split - 3), ::step].reshape(-1, 3), axis=0)
        below = frame[split + 4 :: step, ::step].reshape(-1, 3).astype(np.float32)
        top, bottom = below.max(axis=1), below.min(axis=1)
        chroma = top - bottom
        body = below[(top > 30) & (bottom < 200)]
        body_chroma = chroma[(top > 30) & (bottom < 200)]
        if len(body) < 50:
            continue
        low, high = np.quantile(body_chroma, [0.25, 0.75])
        centres = np.stack([body[body_chroma <= low].mean(axis=0), body[body_chroma >= high].mean(axis=0)])
        for _ in range(6):
            nearest = np.argmin(((body[:, None, :] - centres[None]) ** 2).sum(axis=2), axis=1)
            for cluster in (0, 1):
                if np.any(nearest == cluster):
                    centres[cluster] = np.median(body[nearest == cluster], axis=0)
        if np.linalg.norm(centres[0] - centres[1]) < 20:
            continue
        road, ground = sorted(centres, key=lambda c: float(c.max() - c.min()))
        out[index, 2], out[index, 3] = road, ground
        line = below[bottom > max(float(road.max()) + 50, float(ground.min()) + 30)]
        if len(line) >= 10:
            out[index, 4] = np.median(line, axis=0)
    return out


def measure(frames: np.ndarray, horizon: float = 0.42) -> dict[str, RGB]:
    """Median sky, road, ground and edge-line colours over camera frames (N×H×W×3 uint8).

    See `frame_looks` for how each frame is split. Use it on Godot dataset frames
    to fit a palette; a key is (0, 0, 0) if no frame shows that surface.
    """
    looks = frame_looks(frames, horizon)
    result: dict[str, RGB] = {}
    for key, values in zip(LOOK_KEYS, looks.transpose(1, 0, 2), strict=True):
        values = values[~np.isnan(values).any(axis=1)]
        m = np.median(values, axis=0) if len(values) else np.zeros(3)
        result[key] = (int(round(m[0])), int(round(m[1])), int(round(m[2])))
    return result
