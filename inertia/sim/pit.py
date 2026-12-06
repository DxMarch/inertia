"""A pit lane beside the start/finish straight (the private simulator's `pit.PitLane`).

The private simulator builds its lane with `PitLane.build(track, pit_entry_s_m)`,
and the public runoff code shows how it behaves: while a car is in the lane, its
occupancy map is swapped for one that includes the lane, and the lane's surface
has full grip. Its geometry is not public; this one runs parallel to the
straight on the driver's right (where the bundled circuits' runoff notes put
the pit wall), behind a pit wall, with a ramp in and out.
"""

import copy
import math
from dataclasses import dataclass

import numpy as np
from f1tenth_gym.envs.track import Track
from simulation.grand_prix.race import TrackGeometry

# Scaled from a real pit lane (about 400 m at DISTANCE_SCALE 0.08, 80 km/h).
ENTRY_BEFORE_LINE_M = 18.0
EXIT_AFTER_LINE_M = 16.0
RAMP_M = 6.0
WIDTH_M = 0.5
WALL_GAP_M = 0.35  # from the track edge to the lane's near edge; the pit wall stands in it
BOX_AFTER_LINE_M = 3.0


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    out: np.ndarray = t * t * (3 - 2 * t)
    return out


@dataclass
class PitLane:
    """The lane's centre path from where it leaves the track to where it rejoins."""

    points: np.ndarray  # (n, 2) centre path
    stations: np.ndarray  # (n,) distance along the lane
    track_s: np.ndarray  # (n,) track station alongside each lane point
    lateral: np.ndarray  # (n,) lateral offset from the centreline (left positive)
    width_m: float
    box_m: float  # distance along the lane where the car stops
    entry_s_m: float  # track station where the lane leaves the track
    length_track_m: float
    # The public runoff hook's fields: full grip anywhere in the lane.
    track_start_m: float = 0.0
    track_end_m: float = math.inf
    entry_m: float = 0.0

    @classmethod
    def build(cls, track: TrackGeometry, pit_entry_s_m: float | None = None, *, side: float = -1.0) -> "PitLane":
        length = track.length_m
        entry = (length - ENTRY_BEFORE_LINE_M) if pit_entry_s_m is None else pit_entry_s_m % length
        span = (EXIT_AFTER_LINE_M - (entry - length)) if entry > length / 2 else EXIT_AFTER_LINE_M - entry
        along = np.arange(0.0, span + 1e-9, 0.1)
        s = (entry + along) % length
        edge = np.array([track.width_at(float(v))[0 if side < 0 else 1] for v in s])
        lane = edge + WALL_GAP_M + WIDTH_M / 2
        on_track = edge - 0.2
        ramp = _smoothstep(along / RAMP_M) * _smoothstep((span - along) / RAMP_M)
        lateral = side * (on_track + (lane - on_track) * ramp)
        points = np.array([track.point_at(float(v), float(lat))[:2] for v, lat in zip(s, lateral, strict=True)])
        stations = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        box = float(
            np.interp(ENTRY_BEFORE_LINE_M + BOX_AFTER_LINE_M if pit_entry_s_m is None else span / 2, along, stations)
        )
        return cls(points, stations, s, lateral, WIDTH_M, box, entry, span)

    @property
    def length_m(self) -> float:
        return float(self.stations[-1])

    def project(self, x: float, y: float) -> tuple[float, float]:
        """(distance along the lane, unsigned offset from its centre) of the nearest lane point."""
        d = np.hypot(self.points[:, 0] - x, self.points[:, 1] - y)
        i = int(np.argmin(d))
        return float(self.stations[i]), float(d[i])

    def point_at(self, distance_m: float) -> tuple[float, float, float]:
        """(x, y, heading) on the lane centre `distance_m` from its start."""
        distance_m = min(max(distance_m, 0.0), self.length_m - 0.11)
        i = int(np.searchsorted(self.stations, distance_m, side="right")) - 1
        a, b = self.points[i], self.points[i + 1]
        t = (distance_m - self.stations[i]) / max(self.stations[i + 1] - self.stations[i], 1e-9)
        x, y = a + (b - a) * t
        return float(x), float(y), math.atan2(b[1] - a[1], b[0] - a[0])

    def passed_entry(self, previous_s: float, s: float, track_length_m: float) -> bool:
        """Whether a car moving forward went from `previous_s` to `s` across the lane entry."""
        step = (s - previous_s + track_length_m / 2) % track_length_m - track_length_m / 2
        ahead = (self.entry_s_m - previous_s) % track_length_m
        return 0 < step < track_length_m / 4 and ahead <= step

    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        """Left and right lane edges, for drawing and rasterising."""
        tangent = np.gradient(self.points, axis=0)
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        half = self.width_m / 2
        return self.points + normal * half, self.points - normal * half

    def occupancy(self, track: Track) -> Track:
        """A copy of `track` whose occupancy map also lets cars drive in the lane."""
        from PIL import Image, ImageDraw

        lane_track = copy.copy(track)
        lane_track.spec = copy.copy(track.spec)
        spec = track.spec
        image = Image.fromarray(np.asarray(track.occupancy_map, dtype=np.uint8))
        draw = ImageDraw.Draw(image)
        origin = np.asarray(spec.origin[:2])
        angle = spec.origin[2]
        rotate = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        left, right = (((edge - origin) @ rotate) / spec.resolution for edge in self.edges())
        for i in range(len(self.points) - 1):
            quad = [tuple(p) for p in (left[i], left[i + 1], right[i + 1], right[i])]
            draw.polygon(quad, fill=255)
        lane_track.occupancy_map = np.asarray(image, dtype=np.float32).copy()
        return lane_track
