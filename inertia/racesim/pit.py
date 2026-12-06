"""The pit stop as the race server runs it, from GP1 practice telemetry at Silverstone.

The stop starts at a fixed approach station. The driver steers for 28 m while the server caps the
speed at 2.17 m/s. Then the server drives: entering (15.9 m in 4.4 s, out to 2.77 m off the
centreline where the road is 1.33 m wide), serving (2.0 s stopped, fresh tyres at its end),
exiting (8.8 m, 2.65 s) and merging (11.2 m, 2.8 s) back to the centreline, leaving at 4.5 m/s.
Only Silverstone's approach station is measured; the others are where the dataset's
race_traffic_tyrewear shards show the 2 m/s limiter starting, and 30% of the lap elsewhere.
"""

import math
from dataclasses import dataclass

from inertia.racesim.track import RaceTrack

APPROACH_S = {"Silverstone": 84.0, "Spielberg": 120.0, "Spa": 134.0, "Zandvoort": 82.0}
APPROACH_M, APPROACH_SPEED_MPS = 28.0, 2.17
# The server's phases after the approach: (status, distance m, duration s).
PHASES = (("entering", 15.9, 4.4), ("serving", 0.0, 2.0), ("exiting", 8.8, 2.65), ("merging", 11.2, 2.8))
SERVER_PHASES = tuple(name for name, _, _ in PHASES)
EXIT_SPEED_MPS = 4.5
LANE_GAP_M = 1.44  # lane centre beyond the road edge


@dataclass(frozen=True)
class PitLane:
    approach_s: float  # station where the speed cap starts
    entry_s: float  # station where the server takes over
    length_m: float  # entry to rejoin, along the track
    box_m: float  # entry to the box
    lateral_m: float  # lane centre, negative is right of the centreline


_LANES: dict[str, PitLane] = {}


def pit_lane(track: RaceTrack) -> PitLane:
    if track.name not in _LANES:
        approach = APPROACH_S.get(track.name, 0.3 * track.length_m)
        entry = (approach + APPROACH_M) % track.length_m
        box, length = PHASES[0][1], sum(d for _, d, _ in PHASES)
        side = _lane_side(track, entry, length)
        edge = float(track.geometry.width_at((entry + box) % track.length_m)[0 if side < 0 else 1])
        _LANES[track.name] = PitLane(approach, entry, length, box, side * (edge + LANE_GAP_M))
    return _LANES[track.name]


def _lane_side(track: RaceTrack, entry: float, length: float) -> float:
    """-1 (right of the road, as at Silverstone) unless the lane's tightest bend is too tight to
    run inside it without folding; then +1/-1 puts the lane on that bend's outside."""
    g = track.geometry
    turns = [
        (g.point_at(entry + k + 1.0)[2] - g.point_at(entry + k)[2] + math.pi) % (2 * math.pi) - math.pi
        for k in range(int(length) + 1)
    ]
    tightest = max(turns, key=abs)
    if abs(tightest) * (2.0 * LANE_GAP_M + 2.0) > 1.0:  # radius under the lane's reach plus margin
        return -math.copysign(1.0, tightest)
    return -1.0


def lane_pose(track: RaceTrack, lane: PitLane, progress_m: float, start_lateral: float) -> tuple[float, float, float]:
    """(x, y, yaw) of a car `progress_m` along the lane, heading along its own path."""

    def at(p: float) -> tuple[float, float, float]:
        blend = lane_blend(lane, p)
        start = start_lateral if p < lane.box_m else 0.0
        return track.geometry.point_at(
            (lane.entry_s + p) % track.length_m, start * (1 - blend) + lane.lateral_m * blend
        )

    x, y, heading = at(progress_m)
    ax, ay, _ = at(max(0.0, progress_m - 0.1))
    bx, by, _ = at(min(lane.length_m, progress_m + 0.1))
    yaw = math.atan2(by - ay, bx - ax) if math.hypot(bx - ax, by - ay) > 1e-6 else heading
    return x, y, yaw


def lane_blend(lane: PitLane, progress_m: float) -> float:
    """0 on the track, 1 in the lane: out over the entering phase, back over the merging phase."""
    t = max(0.0, min(1.0, progress_m / lane.box_m, (lane.length_m - progress_m) / PHASES[3][1]))
    return t * t * (3 - 2 * t)
