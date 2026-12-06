"""Race video: the onboard frame beside a panel with a map, timing, tyres, damage and pit status.

Frames go to `ffmpeg` (H.264, plays in browsers) when it is installed, else to
OpenCV's MPEG-4 writer.
"""

import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from inertia.sim.pit import PitLane

COMPOUND_COLOURS = {"soft": (230, 50, 50), "medium": (240, 200, 40), "hard": (235, 235, 235)}
PANEL_W = 360


class RaceVideo:
    def __init__(
        self, path: Path, centerline: np.ndarray, lane: PitLane | None, onboard: tuple[int, int], fps: float = 20.0
    ):
        self.path = path
        self.scale = 2
        self.size = (onboard[0] * self.scale + PANEL_W, max(onboard[1] * self.scale, 480))
        self._map = self._draw_map(centerline, lane)
        self._process: subprocess.Popen[bytes] | None = None
        self._writer: Any = None
        if shutil.which("ffmpeg"):
            self._process = subprocess.Popen(
                [
                    "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{self.size[0]}x{self.size[1]}", "-r", str(fps), "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast", str(path),
                ],
                stdin=subprocess.PIPE,
            )  # fmt: skip
        else:
            self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, self.size)

    def _draw_map(self, centerline: np.ndarray, lane: PitLane | None) -> np.ndarray:
        xy = centerline[:, :2]
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        box = PANEL_W - 40
        self._map_scale = box / float(max(hi - lo))
        self._map_origin = lo
        image = np.full((box + 20, PANEL_W, 3), 25, np.uint8)
        cv2.polylines(image, [self._to_map(xy)], True, (140, 140, 140), 3, cv2.LINE_AA)
        if lane is not None:
            cv2.polylines(image, [self._to_map(lane.points)], False, (90, 160, 230), 2, cv2.LINE_AA)
        start = self._to_map(xy[:1])[0]
        cv2.circle(image, tuple(int(v) for v in start), 4, (255, 255, 255), -1)
        return image

    def _to_map(self, xy: np.ndarray) -> np.ndarray:
        p = (xy - self._map_origin) * self._map_scale
        return np.column_stack((p[:, 0] + 20, PANEL_W - 30 - p[:, 1])).astype(np.int32)

    def add(self, frame: np.ndarray, state: dict[str, Any]) -> None:
        w, h = self.size
        canvas = np.full((h, w, 3), 18, np.uint8)
        big = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_NEAREST)
        canvas[: big.shape[0], : big.shape[1]] = big
        panel = canvas[:, big.shape[1] :]
        panel[: self._map.shape[0]] = self._map
        car = self._to_map(np.array([[state["x"], state["y"]]]))[0]
        cv2.circle(panel, (int(car[0]), int(car[1])), 6, (255, 70, 70), -1, cv2.LINE_AA)

        y = self._map.shape[0] + 10

        def text(line: str, colour: tuple[int, int, int] = (230, 230, 230), size: float = 0.55) -> None:
            nonlocal y
            y += int(30 * size / 0.55)
            cv2.putText(panel, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)

        def bar(value: float, colour: tuple[int, int, int]) -> None:
            nonlocal y
            y += 6
            cv2.rectangle(panel, (14, y), (PANEL_W - 14, y + 10), (60, 60, 60), -1)
            cv2.rectangle(panel, (14, y), (14 + int((PANEL_W - 28) * min(1.0, value)), y + 10), colour, -1)
            y += 10

        minutes, seconds = divmod(state["t"], 60)
        text(f"LAP {state['lap']}/{state['laps']}   {int(minutes)}:{seconds:05.2f}", size=0.7)
        last = state["lap_times"][-1] if state["lap_times"] else None
        best = min(state["lap_times"]) if state["lap_times"] else None
        text(f"last {last or '-'} s   best {best or '-'} s")
        text(f"speed {state['speed']:.2f} m/s   target {state['target']:.2f}")
        compound = state["compound"]
        text(
            f"tyres {compound.upper()}  wear {state['wear'] * 100:.0f}%  grip {state['grip']:.2f}",
            COMPOUND_COLOURS[compound],
        )
        bar(state["wear"], COMPOUND_COLOURS[compound])
        text(f"damage {state['damage'] * 100:.0f}%   track limits {state['strikes']}")
        bar(state["damage"], (230, 80, 60))
        status = state["pit_status"]
        text(f"pit: {status}", (90, 170, 240) if status != "none" else (150, 150, 150))
        rgb = np.ascontiguousarray(canvas)
        if self._process is not None:
            assert self._process.stdin is not None
            self._process.stdin.write(rgb.tobytes())
        else:
            self._writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self._process is not None:
            assert self._process.stdin is not None
            self._process.stdin.close()
            self._process.wait()
            self._process = None
        if self._writer is not None:
            self._writer.release()
            self._writer = None
