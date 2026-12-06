"""The pit stop as the race server runs it, from GP1 practice telemetry at Silverstone.

The stop starts at a fixed approach station. The driver steers for 28 m while the server caps the
speed at 2.17 m/s. Then the server drives: entering (15.9 m in 4.4 s, out to 2.77 m off the
centreline where the road is 1.33 m wide), serving (2.0 s stopped, fresh tyres at its end),
exiting (8.8 m, 2.65 s) and merging (11.2 m, 2.8 s) back to the centreline, leaving at 4.5 m/s.
Spa's stop (GP1 practice telemetry) is the same: approach at 122 m, lane 2.17 m right of the
centreline, merged by 185.9 m. Both lanes are on the right and end 4-5 m before the end of the
first straight of at least 40 m after the first 15% of the lap, not by the pit building at the
start line. The dataset's race_traffic_tyrewear shards show the 2 m/s limiter starting 12.5 m
after those measured approaches (Silverstone 97 m, Spa 134 m), so Spielberg's (120 m) and
Zandvoort's (82 m) approaches are 12.5 m before theirs; Spielberg's fits the same pattern.
Other circuits are placed by that pattern (an assumption), or at 30% of the lap without such a
straight.
"""

import math
from dataclasses import dataclass

from inertia.racesim.track import RaceTrack

APPROACH_S = {"Silverstone": 84.0, "Spielberg": 107.5, "Spa": 122.0, "Zandvoort": 69.5}
APPROACH_M, APPROACH_SPEED_MPS = 28.0, 2.17
# Placement elsewhere, fitted to the stops above: a straight turns under 3 degrees per metre.
STRAIGHT_M, STRAIGHT_FROM, STRAIGHT_TURN_RAD, MERGE_BEFORE_M = 40, 0.15, math.radians(3.0), 4.5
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
        box, length = PHASES[0][1], sum(d for _, d, _ in PHASES)
        approach = APPROACH_S.get(track.name)
        if approach is None:
            approach = _clear_approach(track, _straight_approach(track, length), length)
        entry = (approach + APPROACH_M) % track.length_m
        edge = float(track.geometry.width_at((entry + box) % track.length_m)[0])
        _LANES[track.name] = PitLane(approach, entry, length, box, -(edge + LANE_GAP_M))
    return _LANES[track.name]


def _straight_approach(track: RaceTrack, length: float) -> float:
    """The server's pattern: the lane ends MERGE_BEFORE_M before the end of the first straight of at
    least STRAIGHT_M that starts after STRAIGHT_FROM of the lap."""
    g, laps = track.geometry, int(track.length_m)
    straight = [
        abs((g.point_at(s + 1.0)[2] - g.point_at(float(s))[2] + math.pi) % (2 * math.pi) - math.pi) < STRAIGHT_TURN_RAD
        for s in range(laps)
    ]
    start = None
    for s in range(int(STRAIGHT_FROM * laps), 2 * laps):
        if straight[s % laps]:
            start = s if start is None else start
            continue
        if start is not None and s - start >= STRAIGHT_M:
            return (s - MERGE_BEFORE_M - length - APPROACH_M) % track.length_m
        start = None
    return 0.3 * track.length_m


def _clear_approach(track: RaceTrack, approach: float, length: float) -> float:
    """Move the lane earlier until no bend along it is too tight to run inside (right of the road)
    without folding: the server's lanes at Silverstone and Spa sit on the right and end before
    the next tight right-hander."""
    g = track.geometry
    for back in range(int(0.25 * track.length_m)):
        entry = approach - back + APPROACH_M
        turns = (
            (g.point_at(entry + k + 1.0)[2] - g.point_at(entry + k)[2] + math.pi) % (2 * math.pi) - math.pi
            for k in range(int(length) + 1)
        )
        if all(turn * (2.0 * LANE_GAP_M + 2.0) > -1.0 for turn in turns):
            return (approach - back) % track.length_m
    return approach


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
