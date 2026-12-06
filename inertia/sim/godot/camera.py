"""Godot onboard camera: a Godot process that renders frames for Python.

Mirrors the private simulator's API where the contestant template shows it:

- `open_camera(centerline_widths, config)` is a context manager whose
  `render(x, y, yaw)` returns one frame (time trial).
- `GodotRaceCamera(track, config, colors, pit_lane, car_dimensions=...)` has
  `render(snapshot, idx)`, drawing the other cars, and `close()` (race).

`GodotCamera` underneath starts Godot (under `xvfb-run` when there is no
display), sends it the scene once and then a pose per frame over a local socket.
"""

import json
import math
import os
import shutil
import socket
import struct
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from simulation.grand_prix.runoff import RunoffMap

from inertia.sim.godot import binary, scene

PROJECT = Path(__file__).resolve().parent / "project"
RGB = tuple[int, int, int]


@dataclass(frozen=True)
class CameraSpec:
    """The race's onboard camera (driving_dataset, isaac_usd and gpu_challenge constants)."""

    width: int = 320
    height: int = 240
    hfov_deg: float = 100.0
    # Documented as 0.20 m; the dataset's frames fit 0.225 m best (docs/SIMULATOR.md), as if
    # mounted 0.20 m above a car origin at wheel-axle height.
    height_m: float = 0.225
    pitch_deg: float = 8.0
    forward_m: float = 0.0  # camera ahead of the physics reference point
    supersample: int = 2  # render at this multiple and box-filter down


@dataclass(frozen=True)
class CarModel:
    """F1TENTH car dimensions (`F1TenthPhysics.car_dimensions`)."""

    length_m: float = 0.58
    width_m: float = 0.31
    front_axle_m: float = 0.15875
    rear_axle_m: float = 0.17145


class GodotCamera:
    """Renders one circuit; `render` places the camera and any cars and returns RGB."""

    def __init__(
        self,
        centerline: np.ndarray,
        *,
        camera_seed: int = 0,
        style: str = "race",
        runoff: RunoffMap | None = None,
        spec: CameraSpec = CameraSpec(),
        look: scene.Look | None = None,
        colors: Sequence[RGB] = (),
        car_model: CarModel = CarModel(),
        godot: str | Path | None = None,
        timeout_s: float = 60.0,
        pit_lane: Any = None,
    ) -> None:
        self.spec = spec
        self.look = look if look is not None else scene.look_from_seed(camera_seed)
        self.colors = list(colors)
        built = scene.build(centerline, self.look, style, runoff, scenery_seed=camera_seed, pit_lane=pit_lane)
        self._process: subprocess.Popen[bytes] | None = None
        self._socket: socket.socket | None = None
        self._start(Path(godot) if godot else binary.find(), timeout_s)
        size = (spec.width * spec.supersample, spec.height * spec.supersample)
        header = {
            "op": "setup",
            "size": size,
            "camera": {
                "hfov_deg": spec.hfov_deg,
                "height_m": spec.height_m,
                "pitch_deg": spec.pitch_deg,
                "forward_m": spec.forward_m,
            },
            "environment": {
                "sky_top": self.look.sky_top,
                "sky_horizon": self.look.sky_horizon,
                "ground_horizon": self.look.ground,
                "sun_colour": self.look.sun_colour,
                "sun_elevation_deg": self.look.sun_elevation_deg,
                "sun_azimuth_deg": self.look.sun_azimuth_deg,
            },
            "surfaces": [s.header() for s in built.surfaces],
            "props": [p.header() for p in built.props],
            "cars": [list(c) for c in self.colors],
            "car_model": {
                "length_m": car_model.length_m,
                "width_m": car_model.width_m,
                "front_axle_m": car_model.front_axle_m,
                "rear_axle_m": car_model.rear_axle_m,
            },
        }
        reply, _ = self._request(header, built.payload())
        self.adapter = str(reply.get("adapter", ""))

    def _start(self, godot: Path, timeout_s: float) -> None:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(timeout_s)
        port = listener.getsockname()[1]
        command = [str(godot), "--path", str(PROJECT), "--rendering-driver", "opengl3", "--audio-driver", "Dummy"]
        if not os.environ.get("DISPLAY"):
            xvfb = shutil.which("xvfb-run")
            if xvfb is None:
                raise RuntimeError("Godot needs a display: install xvfb (xvfb-run) or set DISPLAY")
            command = [xvfb, "-a", "-s", "-screen 0 640x480x24", *command]
        self._process = subprocess.Popen(
            [*command, "--", "--port", str(port)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            self._socket, _ = listener.accept()
        except TimeoutError:
            self.close()
            raise RuntimeError("Godot did not connect; run it by hand to see why") from None
        finally:
            listener.close()
        self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._socket.settimeout(timeout_s)

    def _request(self, header: dict[str, Any], payload: bytes = b"") -> tuple[dict[str, Any], bytes]:
        if self._socket is None:
            raise RuntimeError("camera is closed")
        data = json.dumps(header).encode()
        self._socket.sendall(struct.pack("<I", len(data)) + data + struct.pack("<I", len(payload)) + payload)
        reply = json.loads(self._receive())
        body = self._receive()
        if not reply.get("ok"):
            raise RuntimeError(f"Godot refused {header['op']}: {reply}")
        return reply, body

    def _receive(self) -> bytes:
        assert self._socket is not None
        (size,) = struct.unpack("<I", self._exact(4))
        return self._exact(size)

    def _exact(self, size: int) -> bytes:
        assert self._socket is not None
        buffer = bytearray(size)
        view = memoryview(buffer)
        got = 0
        while got < size:
            count = self._socket.recv_into(view[got:])
            if not count:
                raise RuntimeError("Godot closed the connection")
            got += count
        return bytes(buffer)

    def render(
        self, x: float, y: float, yaw: float, cars: Sequence[tuple[float, float, float] | None] = ()
    ) -> np.ndarray:
        """One frame from pose (x, y, yaw); `cars[i]` places car i, None hides it."""
        frame: np.ndarray = self.render_many([(x, y, yaw, cars)])[0]
        return frame

    def render_many(
        self, views: Sequence[tuple[float, float, float, Sequence[tuple[float, float, float] | None]]]
    ) -> np.ndarray:
        """Frames for several poses in one round trip: (N, height, width, 3) uint8."""
        request = {
            "op": "render",
            "views": [
                {
                    "camera": [float(x), float(y), float(yaw)],
                    "cars": [None if c is None else [float(v) for v in c] for c in cars],
                }
                for x, y, yaw, cars in views
            ],
        }
        _, body = self._request(request)
        ss = self.spec.supersample
        frames = np.frombuffer(body, dtype=np.uint8).reshape(len(views), self.spec.height, ss, self.spec.width, ss, 3)
        out: np.ndarray = (frames.astype(np.float32).mean(axis=(2, 4)) + 0.5).astype(np.uint8)
        return out

    def close(self) -> None:
        if self._socket is not None:
            with suppress(OSError, RuntimeError):
                self._request({"op": "quit"})
            self._socket.close()
            self._socket = None
        if self._process is not None:
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._process = None

    def __enter__(self) -> "GodotCamera":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def _spec(config: Any) -> CameraSpec:
    return CameraSpec(
        width=int(getattr(config, "image_width", getattr(config, "camera_width", 320))),
        height=int(getattr(config, "image_height", getattr(config, "camera_height", 240))),
        supersample=int(getattr(config, "camera_supersample", 2)),
    )


@contextmanager
def open_camera(centerline_widths: np.ndarray, config: Any, *, style: str = "dataset") -> Iterator[GodotCamera]:
    """Time-trial camera, as `simulation.grand_prix.time_trial.open_camera` in the private simulator.

    `config` needs `camera_seed`, and may set `image_width`, `image_height` and
    `camera_supersample` (like `TimeTrialConfig`). The private camera only gets
    the centreline, so the default style draws no runoff; pass `style="race"`
    and a `runoff` map via `GodotCamera` for the race server's look.
    """
    camera = GodotCamera(
        centerline_widths, camera_seed=int(getattr(config, "camera_seed", 0)), style=style, spec=_spec(config)
    )
    try:
        yield camera
    finally:
        camera.close()


class GodotRaceCamera:
    """Race camera, as `simulation.grand_prix.godot_camera.GodotRaceCamera`.

    `track` is the circuit's centreline array (N×4) or anything with `xs`, `ys`,
    `w_right`, `w_left` (`TrackGeometry`); `runoff` adds runoff surfaces and
    scenery. `render(snapshot, idx)` draws car `idx`'s view with every other car;
    `snapshot` has `x`, `y` and `yaw` arrays.
    """

    def __init__(
        self,
        track: Any,
        config: Any,
        colors: Sequence[RGB],
        pit_lane: Any = None,
        car_dimensions: Any = None,
        *,
        runoff: RunoffMap | None = None,
        style: str | None = None,
    ) -> None:
        centerline = (
            track
            if isinstance(track, np.ndarray)
            else np.column_stack((track.xs, track.ys, track.w_right, track.w_left))
        )
        self.include_opponents = bool(getattr(config, "include_opponents_in_camera", True))
        model = CarModel()
        if car_dimensions is not None:
            length = getattr(car_dimensions, "length", None) or getattr(car_dimensions, "length_m", None)
            width = getattr(car_dimensions, "width", None) or getattr(car_dimensions, "width_m", None)
            model = CarModel(length_m=float(length or model.length_m), width_m=float(width or model.width_m))
        self.camera = GodotCamera(
            centerline,
            camera_seed=int(getattr(config, "camera_seed", getattr(config, "seed", 0))),
            style=style or ("race" if runoff is not None else "dataset"),
            runoff=runoff,
            spec=CameraSpec(
                width=int(getattr(config, "camera_width", 320)),
                height=int(getattr(config, "camera_height", 240)),
            ),
            colors=colors,
            car_model=model,
            pit_lane=pit_lane if hasattr(pit_lane, "edges") else None,
        )

    def render(self, snapshot: Any, idx: int) -> np.ndarray:
        xs, ys, yaws = (np.asarray(getattr(snapshot, key), dtype=np.float64) for key in ("x", "y", "yaw"))
        cars: list[tuple[float, float, float] | None] = [
            None if (i == idx or not self.include_opponents or not math.isfinite(xs[i])) else (xs[i], ys[i], yaws[i])
            for i in range(len(xs))
        ]
        return self.camera.render(float(xs[idx]), float(ys[idx]), float(yaws[idx]), cars)

    def close(self) -> None:
        self.camera.close()
