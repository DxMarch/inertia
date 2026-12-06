# Texture layout and camera adapted from the organizers' public simulator:
# https://github.com/Zakee47/cognition-grand-prix-sim/blob/e91c1b4f0de0121402864c60c7b5cb87870888aa/src/simulation/grand_prix/pov.py

"""Track textures and palettes for the local ground-plane camera.

The public simulator's texture draws every circuit at its mean width and paints
all runoff as grass. This one follows the per-point widths the physics uses, can
paint runoff surfaces (asphalt, gravel, concrete) and takes a `Palette`, so the
local camera can approximate the competition's Godot look or be randomised for
training. `PovCamera` from the public simulator does the per-frame rendering.
"""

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

# Estimates from docs/DATA.md ("soft textures, thin white edge lines, no kerbs";
# ground green, olive or orange-brown by circuit). Fit them to dataset frames with
# `measure` before relying on them.
_GODOT = replace(LOCAL, name="godot", kerb_a=None, ground_noise=5, tarmac_noise=3, line_width_m=0.04, blur_px=1.5)
PALETTES = {
    "local": LOCAL,
    "godot-green": replace(_GODOT, name="godot-green", ground=(70, 120, 60), tarmac=(85, 85, 90)),
    "godot-olive": replace(_GODOT, name="godot-olive", ground=(110, 115, 65), tarmac=(85, 85, 90)),
    "godot-ochre": replace(_GODOT, name="godot-ochre", ground=(160, 110, 70), tarmac=(80, 80, 85)),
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
    """Domain randomisation: plausible ground, tarmac and sky colours, kerbs on or off."""

    def colour(low: RGB, high: RGB) -> RGB:
        r, g, b = (int(rng.integers(lo, hi + 1)) for lo, hi in zip(low, high, strict=True))
        return (r, g, b)

    grey = int(rng.integers(55, 115))
    tint = rng.integers(-6, 7, 3)
    tarmac = (grey + int(tint[0]), grey + int(tint[1]), grey + int(tint[2]))
    hue = rng.choice(["green", "olive", "ochre", "dry"])
    ground = {
        "green": colour((30, 90, 30), (90, 150, 80)),
        "olive": colour((90, 100, 50), (130, 135, 80)),
        "ochre": colour((130, 90, 50), (190, 130, 90)),
        "dry": colour((140, 130, 90), (190, 175, 130)),
    }[str(hue)]
    kerbs = rng.random() < 0.5
    return Palette(
        f"random-{hue}",
        ground=ground,
        ground_noise=float(rng.uniform(2, 16)),
        tarmac=tarmac,
        tarmac_noise=float(rng.uniform(2, 12)),
        line=colour((200, 200, 200), (250, 250, 250)),
        kerb_a=colour((170, 10, 10), (230, 60, 60)) if kerbs else None,
        kerb_b=colour((215, 215, 215), (245, 245, 245)),
        sky_top=colour((60, 110, 180), (140, 180, 235)),
        sky_horizon=colour((160, 185, 205), (225, 230, 240)),
        runoff=bool(rng.random() < 0.5),
        line_width_m=float(rng.uniform(0.03, 0.08)),
        blur_px=float(rng.uniform(0, 2.5)),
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


def measure(frames: np.ndarray, horizon: float = 0.42) -> dict[str, RGB]:
    """Median sky, road and ground colours of camera frames (N×H×W×3 uint8).

    Road is the grey pixels below the horizon (R ≈ G ≈ B, as `cv_planner` finds it),
    ground the rest below the horizon. Use it on Godot dataset frames to fit a palette.
    """
    frames = np.asarray(frames)
    if frames.ndim == 3:
        frames = frames[None]
    split = int(frames.shape[1] * horizon)
    sky = frames[:, : max(1, split - 4)].reshape(-1, 3)
    below = frames[:, split + 4 :].reshape(-1, 3).astype(np.int16)
    r, g, b = below.T
    grey = (np.abs(r - g) <= 12) & (np.abs(b - g) <= 14) & (g < 200)

    def median(pixels: np.ndarray) -> RGB:
        if not len(pixels):
            return (0, 0, 0)
        m = np.median(pixels, axis=0)
        return (int(m[0]), int(m[1]), int(m[2]))

    return {"sky": median(sky), "road": median(below[grey]), "ground": median(below[~grey])}
