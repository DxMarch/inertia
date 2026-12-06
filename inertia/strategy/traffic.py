"""Rule-based traffic layer on top of any lane-keeping policy, driven only by the opponent radar.

Assumed radar conventions (ego frame, like the steering sign): `longitudinal_m` > 0 ahead,
`lateral_m` > 0 to the left; `range_m` >= 0; dimensions in metres. Where a field's sign could be
read either way (closing speed) the layer takes the more cautious interpretation.

What it does:
  * Follow: for cars in our predicted path ahead, cap the target speed so we keep a time headway
    and can always brake down to the leader's speed before reaching it (no rear-ending). Behind a
    stopped car (e.g. a retired one) the cap reaches 0 at the standstill gap, and such cars count
    as in our path within a wider corridor (`traffic_corridor_stopped`).
  * Optional overtake nudge (`overtake_bias` > 0): when we are held up by a car in our path, add a
    small steering bias away from it; the lane-keeping policy pulls back, so the result is a small
    lateral offset. Off by default until it has been validated in races.
"""

import math
from collections.abc import Mapping
from typing import Any

from simulation.grand_prix.policy import Observation

DEFAULTS: dict[str, float] = {
    "traffic": 1.0,  # 1 = on, 0 = off (JSON true/false also work)
    "traffic_range_m": 20.0,  # ignore cars further ahead than this
    "traffic_headway_s": 0.45,  # following time gap (bumper to bumper)
    "traffic_gap_lengths": 0.6,  # standstill gap, in car lengths
    "traffic_brake_mps2": 4.0,  # deceleration we plan with (well under the car's limit)
    "traffic_corridor": 1.6,  # in-path if |lateral offset from our path| < corridor * car width
    "traffic_corridor_stopped": 2.4,  # wider window for (nearly) stopped cars, e.g. retired ones
    "traffic_min_speed": 0.0,  # 0: stop behind a stopped car instead of creeping into it
    "overtake_bias": 0.0,  # rad of steering bias away from a blocking car (0 = off)
    "overtake_range_m": 6.0,
}

_DEFAULT_LENGTH, _DEFAULT_WIDTH = 0.58, 0.31  # F1TENTH chassis, used if the radar omits dimensions


def _get(reading: Any, name: str, default: float = 0.0) -> float:
    value = getattr(reading, name, None)
    if value is None and isinstance(reading, dict):
        value = reading.get(name)
    try:
        number = float(value)  # type: ignore[arg-type]  # None and junk land in the except
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


class TrafficLayer:
    def __init__(self, config: Mapping[str, float]) -> None:
        self.cfg = {key: float(config.get(key, value)) for key, value in DEFAULTS.items()}
        self.prev_gap: float | None = None
        self.prev_tick: int | None = None
        self.closing_est = 0.0

    def apply(self, steer: float, speed: float, observation: Observation) -> tuple[float, float]:
        cfg = self.cfg
        if not cfg["traffic"]:
            return steer, speed
        ego_speed = max(0.0, float(observation.speed_mps))
        blocker: tuple[float, float, float, float, float] | None = None
        for reading in getattr(observation, "opponents", ()) or ():
            valid = getattr(reading, "valid", None)
            if valid is None and isinstance(reading, dict):
                valid = reading.get("valid")
            if not valid:
                continue
            lon, lat = _get(reading, "longitudinal_m"), _get(reading, "lateral_m")
            length = _get(reading, "length_m") or _DEFAULT_LENGTH
            width = _get(reading, "width_m") or _DEFAULT_WIDTH
            if lon <= 0.3 * length or lon > cfg["traffic_range_m"]:
                continue  # behind, alongside, or far away
            # Lateral offset from where our current steering takes us (bicycle model, wheelbase ~0.57 L).
            wheelbase = 0.57 * length
            path_lat = lon * lon * math.tan(steer) / (2 * wheelbase)
            closing = _get(reading, "closing_speed_mps")
            # A car we close on at about our own speed is (nearly) stopped: give it a wider berth.
            stopped = ego_speed > 0.5 and ego_speed - max(closing, 0.0) < 1.0
            corridor = cfg["traffic_corridor_stopped" if stopped else "traffic_corridor"] * width
            if abs(lat - path_lat) > corridor and abs(lat) > corridor:
                continue
            gap = lon - length  # centre-to-centre minus two half lengths
            if blocker is None or gap < blocker[0]:
                blocker = (gap, length, closing, lat - path_lat, width)
        tick = getattr(observation, "tick", None)
        if blocker is None:
            self.prev_gap, self.prev_tick = None, None
            return steer, speed

        gap, length, closing_field, rel_lat, width = blocker
        # Own closing-speed estimate from consecutive ticks (20 Hz), smoothed; trust the more cautious one.
        if self.prev_gap is not None and tick is not None and self.prev_tick is not None and tick == self.prev_tick + 1:
            est = (self.prev_gap - gap) / 0.05
            self.closing_est = 0.6 * self.closing_est + 0.4 * max(-10.0, min(10.0, est))
        else:
            self.closing_est = max(0.0, closing_field)
        self.prev_gap, self.prev_tick = gap, tick
        closing = max(closing_field, self.closing_est)
        lead_speed = max(0.0, ego_speed - closing)

        free = max(0.0, gap - cfg["traffic_gap_lengths"] * length)
        headway_cap = free / cfg["traffic_headway_s"]
        brake_cap = lead_speed + math.sqrt(2 * cfg["traffic_brake_mps2"] * free)
        cap = max(cfg["traffic_min_speed"], min(headway_cap, brake_cap))
        if cap < speed:
            speed = cap
            if cfg["overtake_bias"] > 0 and gap < cfg["overtake_range_m"]:
                away = -1.0 if rel_lat >= 0 else 1.0  # car left of our path -> steer right, and vice versa
                closeness = 1.0 - gap / cfg["overtake_range_m"]
                steer += away * cfg["overtake_bias"] * closeness
        return steer, speed
