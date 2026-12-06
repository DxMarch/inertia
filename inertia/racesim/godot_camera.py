"""Onboard camera rendered by Godot 4, like the race server, instead of the NumPy approximation.

The circuit is built from the public map (road, white edge lines, red and white kerbs, run-off
surfaces and the pit lane, with grass, hills and sky around it) and handed to `godot/server.gd`,
which renders one frame per request over a local socket. Godot runs its OpenGL renderer, so it
works on a GPU or on CPU through Mesa's llvmpipe; without a display it runs under `xvfb-run`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from inertia.racesim.camera import CAR_LIVERIES, KERB_RED, KERB_STRIPE_M, KERB_WHITE, SURFACE_COLOURS, CarPose
from inertia.racesim.pit import lane_blend, pit_lane
from inertia.racesim.track import RaceTrack

PROJECT = Path(__file__).with_name("godot")
# Scene colours are as the camera shows them on sunlit flat ground (GP1 replay samples),
# not albedos; `_albedo` inverts server.gd's lighting, measured by rendering flat grey scenes.
GRASS = (75, 101, 63)
TARMAC = (105, 90, 93)  # the dataset's mauve-grey road
PIT_TARMAC = (108, 100, 124)  # the dataset's lilac pit lane
LINE = (176, 155, 155)  # shows as the dataset's light edge band
LINE_WIDTH_M = 0.047  # fitted to the band's width in the dataset's onboard frames
# Noise textures server.gd multiplies into a surface: (metres per 256-texel tile, darkest shade,
# value-noise frequency per texel). Gravel is ~2 cm stones; the road has the dataset's ~0.5 m blotches.
GRAVEL_SPECKLE = (5.0, 0.6, 0.9)
ROAD_MOTTLE = (12.0, 0.55, 0.12)
SCENE_VERSION = 24  # bump when build_scene changes, to refresh cached scenes
# The dataset's onboard frames show grass right past the edge band, without the map's kerbs and
# run-off (see docs/IDEAS.md).
KERBS_AND_RUNOFF = False
# Fitted to the GP1 replay's 1280x720 chase cam on the Spielberg main straight: road-edge
# vanishing point plus the car's rear-wheel width and wheel rows (docs/RACESIM.md).
CHASE_HFOV_DEG = 97.0  # ~65 deg vertical at 16:9
CHASE_HEIGHT_M = 0.32
CHASE_PITCH_DEG = 13.0
CHASE_BACK_M = 0.87  # behind the car's centre
CHASE_FOLLOW = 0.15  # per-frame share of the heading change the camera catches up (it lags in corners)


def find_godot() -> str:
    env = (os.environ.get("INERTIA_GODOT"), os.environ.get("GODOT_BIN"))  # GODOT_BIN: the private sim's name
    for candidate in (*env, shutil.which("godot"), shutil.which("godot4")):
        if candidate:
            return candidate
    local = sorted(Path.home().glob("godot/Godot_v4*_linux.x86_64"))
    if local:
        return str(local[-1])
    raise FileNotFoundError("Godot 4 not found: set GODOT_BIN (or INERTIA_GODOT) or put `godot` on PATH")


_ALBEDO_LEVELS = (0.0, 24.0, 48.0, 80.0, 120.0, 170.0, 230.0)
_SHOWN_LEVELS = (13.0, 45.0, 71.0, 109.0, 161.0, 226.0, 255.0)


def _albedo(shown: tuple[int, int, int]) -> tuple[int, int, int]:
    r, g, b = (int(round(float(np.interp(v, _SHOWN_LEVELS, _ALBEDO_LEVELS)))) for v in shown)
    return r, g, b


class _Mesh:
    def __init__(self, roughness: float = 0.9, speckle: tuple[float, float, float] | None = None) -> None:
        self.speckle = speckle
        self.vertices: list[float] = []
        self.colours: list[int] = []
        self.roughness = roughness

    def quad(self, a, b, c, d, shown: tuple[int, int, int]) -> None:
        colour = _albedo(shown)
        if self.speckle:  # brighten by the noise's mean shade to keep the colour on average
            mean = (1 + self.speckle[1]) / 2
            red, green, blue = (min(255, round(v / mean)) for v in colour)
            colour = (red, green, blue)
        # a->b and d->c run along the track. On the inside of a bend tighter than the strip's offset the
        # inner one runs backwards and the quad folds over its neighbours: pin that edge to one point.
        if (b[0] - a[0]) * (c[0] - d[0]) + (b[1] - a[1]) * (c[1] - d[1]) <= 0:
            if math.dist(a[:2], b[:2]) < math.dist(c[:2], d[:2]):
                b = a
            else:
                c = d
        for tri in ((a, b, c), (a, c, d)):
            p, q, r = tri
            area = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
            if area == 0:
                continue
            if area > 0:  # Godot lights a face by its winding: wind every triangle the same way from above
                q, r = r, q
            for v in (p, q, r):
                self.vertices.extend((float(v[0]), float(v[1]), float(v[2])))
                self.colours.extend(colour)

    def as_json(self) -> dict:
        return {
            "vertices": self.vertices,
            "colours": self.colours,
            "roughness": self.roughness,
            "speckle": list(self.speckle) if self.speckle else None,
        }


def build_scene(track: RaceTrack, seed: int = 0, step: float = KERB_STRIPE_M) -> list[dict]:
    """Triangle meshes of the circuit in sim coordinates (x, y, z up), coloured per vertex."""
    rng = np.random.default_rng(seed)
    g, runoff = track.geometry, track.runoff
    stations = np.arange(0.0, g.length_m, step).tolist()
    segments = np.minimum(np.searchsorted(g.cumulative_s, stations, side="right") - 1, len(runoff.edges) - 1).tolist()
    surface = _Mesh()
    gravel = _Mesh(speckle=GRAVEL_SPECKLE)
    tarmac = _Mesh(speckle=ROAD_MOTTLE)

    def at(s: float, lateral: float, z: float = 0.0) -> tuple[float, float, float]:
        x, y, _ = g.point_at(s % g.length_m, lateral)
        return x, y, z

    for k, s0 in enumerate(stations):
        s1 = s0 + step
        seg = segments[k]
        widths = g.width_at(s0)
        tarmac.quad(
            at(s0, -widths[0] + LINE_WIDTH_M),
            at(s1, -widths[0] + LINE_WIDTH_M),
            at(s1, widths[1] - LINE_WIDTH_M),
            at(s0, widths[1] - LINE_WIDTH_M),
            TARMAC,
        )
        for side, sign in ((0, -1.0), (1, 1.0)):
            inner = widths[side]
            surface.quad(
                at(s0, sign * (inner - LINE_WIDTH_M)),
                at(s1, sign * (inner - LINE_WIDTH_M)),
                at(s1, sign * inner),
                at(s0, sign * inner),
                LINE,
            )
            profile = runoff.profiles[runoff.edges[seg, side]]
            for kind, band in profile.bands if KERBS_AND_RUNOFF else ():
                outer = inner + band
                if kind in ("flat", "sawtooth"):
                    colour = KERB_RED if k % 2 == 0 else KERB_WHITE
                    lift = 0.006 if kind == "sawtooth" else 0.003
                elif kind == "gravel":  # speckle comes from a noise texture in server.gd
                    gravel.quad(
                        at(s0, sign * inner),
                        at(s1, sign * inner),
                        at(s1, sign * outer),
                        at(s0, sign * outer),
                        SURFACE_COLOURS[kind],
                    )
                    inner = outer
                    continue
                else:
                    base = np.asarray(SURFACE_COLOURS.get(kind, GRASS), float)
                    r, gr, b = (int(v) for v in np.clip(base + rng.normal(0, 4), 0, 255))
                    colour = (r, gr, b)
                    lift = 0.0
                surface.quad(
                    at(s0, sign * inner, lift),
                    at(s1, sign * inner, lift),
                    at(s1, sign * outer, lift),
                    at(s0, sign * outer, lift),
                    colour,
                )
                inner = outer

    lane = pit_lane(track)  # drawn over the kerbs and run-off it replaces
    lane_side = 1.0 if lane.lateral_m > 0 else -1.0
    edge = 0 if lane_side < 0 else 1
    for k in range(int(lane.length_m / step)):
        s0, s1 = lane.entry_s + k * step, lane.entry_s + (k + 1) * step
        progress = (k + 0.5) * step
        blend = lane_blend(lane, progress)
        road = float(g.width_at(s0 % g.length_m)[edge])
        outer = abs(lane.lateral_m) * blend + road * (1 - blend) + 0.3 * blend  # tapers into the road
        surface.quad(
            at(s0, lane_side * road, 0.008),
            at(s1, lane_side * road, 0.008),
            at(s1, lane_side * outer, 0.008),
            at(s0, lane_side * outer, 0.008),
            PIT_TARMAC,
        )
        surface.quad(
            at(s0, lane_side * outer, 0.009),
            at(s1, lane_side * outer, 0.009),
            at(s1, lane_side * (outer + LINE_WIDTH_M), 0.009),
            at(s0, lane_side * (outer + LINE_WIDTH_M), 0.009),
            LINE,
        )
    ground = _Mesh(1.0)
    xs, ys = g.xs, g.ys
    cx, cy = float(xs.mean()), float(ys.mean())
    reach = float(max(np.ptp(xs), np.ptp(ys))) + 60.0
    ground.quad(
        (cx - reach, cy - reach, -0.004),
        (cx + reach, cy - reach, -0.004),
        (cx + reach, cy + reach, -0.004),
        (cx - reach, cy + reach, -0.004),
        GRASS,
    )
    return [mesh.as_json() for mesh in (ground, tarmac, surface, gravel) if mesh.vertices]


def camera_pose(
    x: float,
    y: float,
    yaw: float,
    view_yaw: float | None,
    back: float,
    height: float,
    pitch_deg: float,
    follow: float = 1.0,
) -> tuple[float, float, float, float, float]:
    """(x, y, z, yaw, pitch down) of a camera `back` metres behind the car whose heading closes
    `follow` of the gap to the car's each frame (1 = rigid, starting from `view_yaw`)."""
    view = yaw
    if view_yaw is not None:
        view = view_yaw + follow * math.remainder(yaw - view_yaw, 2 * math.pi)
    return x - back * math.cos(view), y - back * math.sin(view), height, view, pitch_deg


@dataclass
class GodotCamera:
    """Same interface as `RaceCamera.render`: pose in, (height, width, 3) uint8 RGB frame out.

    The defaults are the onboard camera the policy sees (the template's 100 deg / 0.20 m / 8 deg).
    `GodotCamera.chase` is the broadcast chase cam: `cam_back` metres behind the car, which is drawn
    in `ego_colour`.
    """

    track: RaceTrack
    width: int = 320
    height: int = 240
    hfov_deg: float = 100.0
    cam_height: float = 0.20
    pitch_deg: float = 8.0
    seed: int = 0
    port: int = 0
    cam_back: float = 0.0
    follow: float = 1.0
    ego_colour: tuple[int, int, int] | None = None
    _view_yaw: float | None = field(default=None, init=False, repr=False)
    _process: subprocess.Popen | None = field(default=None, init=False, repr=False)
    _sock: socket.socket | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # A per-user cache (not the shared temp dir), keyed by the circuit's geometry as well as its name.
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "inertia" / "racesim"
        cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        if cache.is_symlink() or cache.stat().st_uid != os.getuid():
            raise PermissionError(f"refusing scene cache {cache}: not a directory owned by this user")
        digest = hashlib.sha1(np.ascontiguousarray(self.track.assets.centerline_widths).tobytes()).hexdigest()[:10]
        key = f"{self.track.name}-{digest}"
        scene = cache / f"{key}-{self.seed}-v{SCENE_VERSION}.json"
        if not scene.exists():
            payload = {
                "meshes": build_scene(self.track, self.seed),
                "width": self.width,
                "height": self.height,
                "hfov_deg": self.hfov_deg,
                "cam_height": self.cam_height,
                "pitch_deg": self.pitch_deg,
            }
            scene.write_text(json.dumps(payload))
        else:
            payload = json.loads(scene.read_text())
            payload.update(
                width=self.width,
                height=self.height,
                hfov_deg=self.hfov_deg,
                cam_height=self.cam_height,
                pitch_deg=self.pitch_deg,
            )
            scene = cache / f"{key}-{self.seed}-v{SCENE_VERSION}-{self.width}x{self.height}-{self.hfov_deg}.json"
            scene.write_text(json.dumps(payload))
        port = self.port or _free_port()
        command = [
            find_godot(),
            "--rendering-driver",
            "opengl3",
            "--path",
            str(PROJECT),
            "-s",
            "server.gd",
            "--",
            str(scene),
            str(port),
        ]
        if not os.environ.get("DISPLAY"):
            command = ["xvfb-run", "-a", "-s", "-screen 0 640x480x24", *command]
        self._process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            preexec_fn=_die_with_parent,
        )
        deadline = time.monotonic() + 120
        while True:
            try:
                self._sock = socket.create_connection(("127.0.0.1", port), timeout=60)
                break
            except OSError:
                if time.monotonic() > deadline or self._process.poll() is not None:
                    raise RuntimeError("Godot render server did not start") from None
                time.sleep(0.2)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    @classmethod
    def chase(cls, track: RaceTrack, ego_colour: tuple[int, int, int], **kwargs) -> GodotCamera:
        rig = dict(
            width=640,
            height=360,
            hfov_deg=CHASE_HFOV_DEG,
            cam_height=CHASE_HEIGHT_M,
            pitch_deg=CHASE_PITCH_DEG,
            cam_back=CHASE_BACK_M,
            follow=CHASE_FOLLOW,
        )
        return cls(track, ego_colour=ego_colour, **{**rig, **kwargs})

    def render(self, x: float, y: float, yaw: float, cars: list[CarPose] | tuple[CarPose, ...] = ()) -> np.ndarray:
        assert self._sock is not None
        if self.ego_colour is not None:
            cars = [CarPose(x, y, yaw, self.ego_colour), *cars]
        cam = camera_pose(x, y, yaw, self._view_yaw, self.cam_back, self.cam_height, self.pitch_deg, self.follow)
        self._view_yaw = cam[3]
        request = {
            "cam": list(cam),
            "cars": [[c.x, c.y, c.yaw, *c.colour, *CAR_LIVERIES.get(c.colour, c.colour)] for c in cars],
        }
        self._sock.sendall((json.dumps(request) + "\n").encode())
        size = self.width * self.height * 3
        data = bytearray()
        while len(data) < size:
            chunk = self._sock.recv(size - len(data))
            if not chunk:
                raise RuntimeError("Godot render server closed the connection")
            data.extend(chunk)
        return np.frombuffer(bytes(data), np.uint8).reshape(self.height, self.width, 3)

    def close(self) -> None:
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.sendall(b'{"quit": true}\n')
            self._sock.close()
            self._sock = None
        if self._process is not None:
            try:  # Godot, and xvfb-run with its virtual display when headless, share one process group
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self._process.pid, signal.SIGTERM)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self._process.wait(timeout=5)
            self._process = None

    def __del__(self) -> None:
        self.close()


def _die_with_parent() -> None:
    """In the renderer's own session, still stop it if the race process is killed (Linux)."""
    with contextlib.suppress(OSError, AttributeError):
        import ctypes

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
