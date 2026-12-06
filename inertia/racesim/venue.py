"""Pit building and grandstands from the organizers' venue data, and the pit lane built beside them.

`data/venues.json` is `simulation/godot/raceviz/tracks/grandstands.json` from the portal's circuit
sources (https://cognition-grand-prix.vercel.app/static/circuits/source.zip). Each fixture is
`[name, x, y, heading, length, depth, kind]`: position and heading in map coordinates, size in real
metres, and kind `"pit"` for the pit building or whether a grandstand has a roof.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from inertia.racesim.track import RaceTrack

VENUES = Path(__file__).with_name("data") / "venues.json"
RAMP_M = 6.0  # pit entry and exit lanes, merging to and from the track
LANE_CLEARANCE_M = 0.3  # pit lane centre to the pit garages' front
EDGE_CLEARANCE_M = 0.35  # minimum pit lane centre to the white line


@dataclass(frozen=True)
class Fixture:
    name: str
    x: float
    y: float
    heading: float
    length_m: float  # in map metres
    depth_m: float
    pit: bool
    covered: bool


@dataclass(frozen=True)
class PitLane:
    entry_s: float  # station where cars leave the track
    length_m: float  # entry to exit, along the track
    box_m: float  # distance from the entry to the box
    lateral_m: float  # lane centre, negative is right of the centreline


@cache
def _venues() -> dict:
    data: dict = json.loads(VENUES.read_text())
    return data


def fixtures(track: RaceTrack) -> list[Fixture]:
    venue = _venues().get(track.name)
    if venue is None:
        return []
    scale = venue["lap_m"] / _REAL_LAP_M.get(track.name, venue["lap_m"] / 0.08)
    return [
        Fixture(name, x, y, heading, length * scale, depth * scale, kind == "pit", kind is True)
        for name, x, y, heading, length, depth, kind in venue["fixtures"]
    ]


FALLBACK_ENTRY_M = 10.0
_LANES: dict[str, PitLane] = {}


def pit_lane(track: RaceTrack) -> PitLane:
    """Along the pit building when the venue has one, else 40 m on the right from 10 m past the line."""
    if track.name not in _LANES:
        _LANES[track.name] = _build_pit_lane(track)
    return _LANES[track.name]


def _build_pit_lane(track: RaceTrack) -> PitLane:
    g = track.geometry
    building = next((f for f in fixtures(track) if f.pit), None)
    if building is None:
        # past the line, so a stop asked for once the window opens on that lap is still served
        return PitLane(FALLBACK_ENTRY_M, 40.0, 20.0, -(float(g.width_at(FALLBACK_ENTRY_M)[0]) + 0.9))
    at = g.project(building.x, building.y)
    side = math.copysign(1.0, at.lateral_m)
    edge = float(g.width_at(at.s_m)[0 if side < 0 else 1])
    lateral = max(edge + EDGE_CLEARANCE_M, abs(at.lateral_m) - building.depth_m / 2 - LANE_CLEARANCE_M)
    length = building.length_m + 2 * RAMP_M
    return PitLane((at.s_m - length / 2) % track.length_m, length, length / 2, side * lateral)


# Real lap lengths, to convert fixture sizes to map metres (about 0.08 on every circuit).
_REAL_LAP_M = {"Spielberg": 4318.0, "Spa": 7004.0, "Silverstone": 5891.0, "Zandvoort": 4259.0}
