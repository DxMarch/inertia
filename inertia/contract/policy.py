"""Grand Prix policy ABI v1 for local practice.

A policy entry point is ``module:attribute``. The runner resolves that attribute,
optionally calls ``load(weights_dir)`` once, then calls ``drive(observation)`` (or
the attribute itself when it is callable) once per control tick. Drive must return
an :class:`Action`.
"""

from dataclasses import dataclass, field
import math
from numbers import Real

import numpy as np

from .tyres import COMPOUNDS, DEFAULT_COMPOUND, validate_compound

POLICY_ABI_VERSION = 1
OPPONENT_SLOTS = 4


@dataclass(frozen=True)
class RaceSituation:
    """Timing tower and own-car strategy signals, not a map or opponent poses."""

    position: int
    lap: int
    total_laps: int
    gap_ahead_m: float | None
    gap_behind_m: float | None
    grip_fraction: float
    pit_window_open: bool
    pit_status: str
    pit_requested: bool
    mandatory_stop_served: bool
    tyre_compound: str = DEFAULT_COMPOUND
    tyre_age_laps: float = 0.0
    compounds_used: tuple[str, ...] = ()
    track_degradation: float = 1.0
    track_abrasion: float = 1.0
    pit_compound_requested: str | None = None
    two_compound_satisfied: bool = False

    def __post_init__(self) -> None:
        validate_compound(self.tyre_compound)
        if self.pit_compound_requested is not None:
            validate_compound(self.pit_compound_requested)
        if not isinstance(self.compounds_used, tuple):
            object.__setattr__(self, "compounds_used", tuple(self.compounds_used))
        for compound in self.compounds_used:
            validate_compound(compound)


@dataclass(frozen=True)
class OpponentReading:
    """Relative state and collision-body dimensions of one nearby car."""

    valid: bool = False
    range_m: float = 0.0
    longitudinal_m: float = 0.0
    lateral_m: float = 0.0
    side: int = 0
    track_gap_m: float = 0.0
    closing_speed_mps: float = 0.0
    track_closing_speed_mps: float = 0.0
    relative_heading_rad: float = 0.0
    length_m: float = 0.0
    width_m: float = 0.0


EMPTY_OPPONENTS = (OpponentReading(),) * OPPONENT_SLOTS


@dataclass(frozen=True)
class CarState:
    """Own-car damage, tyre wear, compound and cumulative track-limit strikes."""

    damage_fraction: float = 0.0
    tyre_wear: float = 0.0
    track_limit_strikes: int = 0
    tyre_compound: str = DEFAULT_COMPOUND

    def __post_init__(self) -> None:
        validate_compound(self.tyre_compound)


@dataclass(frozen=True)
class Observation:
    """Forward RGB, speed, nearby traffic and own-car state at a simulation tick."""

    frame: np.ndarray
    speed_mps: float
    tick: int
    phase: str
    tyre_wear: float | None = None
    situation: RaceSituation | None = field(default=None, kw_only=True)
    opponents: tuple[OpponentReading, ...] = field(default=EMPTY_OPPONENTS, kw_only=True)
    car_state: CarState | None = field(default=None, kw_only=True)
    previous_frame: np.ndarray | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        frame = self.frame
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or not all(1 <= dimension <= 512 for dimension in frame.shape[:2])
        ):
            raise ValueError("frame must be a uint8 H×W×3 RGB array of at most 512×512")
        previous = self.previous_frame
        if previous is not None and (
            not isinstance(previous, np.ndarray)
            or previous.dtype != np.uint8
            or previous.shape != frame.shape
        ):
            raise ValueError("previous_frame must match the current RGB frame's shape and dtype")
        if not isinstance(self.speed_mps, Real) or not math.isfinite(self.speed_mps):
            raise ValueError("speed_mps must be finite")
        if type(self.tick) is not int or self.tick < 0:
            raise ValueError("tick must be a nonnegative integer")
        if not isinstance(self.phase, str) or not 1 <= len(self.phase) <= 32:
            raise ValueError("phase must be a nonempty string of at most 32 characters")
        if self.tyre_wear is not None and (not _finite_number(self.tyre_wear) or not 0 <= self.tyre_wear <= 1):
            raise ValueError("tyre_wear must be between zero and one")


class FrameHistory:
    """Retain one unmodified RGB frame per driver's control stream."""

    def __init__(self) -> None:
        self._tick = -1
        self._frame: np.ndarray | None = None

    def advance(self, frame: np.ndarray, tick: int) -> np.ndarray | None:
        previous = self._frame
        if previous is None or tick != self._tick + 1 or previous.shape != frame.shape:
            previous = None
        self._tick = tick
        self._frame = np.frombuffer(frame.tobytes(), dtype=frame.dtype).reshape(frame.shape)
        return previous


@dataclass(frozen=True)
class Action:
    """A steering angle, target speed, and optional pit/compound request."""

    steering_rad: float
    target_speed_mps: float
    pit_request: bool = False
    pit_compound: str | None = None

    def __post_init__(self) -> None:
        if not _finite_number(self.steering_rad):
            raise ValueError("steering_rad must be finite")
        if not _finite_number(self.target_speed_mps) or self.target_speed_mps < 0:
            raise ValueError("target_speed_mps must be finite and nonnegative")
        if type(self.pit_request) is not bool:
            raise ValueError("pit_request must be a boolean")
        if self.pit_compound is not None:
            validate_compound(self.pit_compound)


def _finite_number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
