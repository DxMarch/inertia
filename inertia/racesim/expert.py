"""Map-aware opponent drivers ("bots") with video-game style difficulty levels.

A bot follows a lateral offset along the centreline: the centreline itself at easy, blending into
a minimum-curvature racing line (outside-apex-outside, using kerbs where the map has them) at
higher levels. Its speed comes from a grip-limited profile along that line. Noise adds steering
jitter, a wandering line, lap-to-lap pace changes and occasional mistakes. Traffic rules: follow
the car ahead at a safe gap, pass on the side with more room, and cover the inside when attacked.
"""

import math
from dataclasses import dataclass, field, replace

import numpy as np

from inertia.racesim.track import PROFILE_STEP_M, RaceTrack

WHEELBASE_M = 0.33
MAX_STEER_RAD = 0.4189
CONTROL_DT = 0.05
CAR_HALF_WIDTH_M = 0.155
RECOVERY_SPEED_MPS = 1.5  # crawling back to the road after going off, a spin or a wall hit
PASS_ROOM_M = 0.55  # beside a car: half its width, ours and an edge margin
RECOVERY_HEADING_RAD = 0.7


@dataclass(frozen=True)
class Noise:
    steer_rad: float = 0.02  # std of an autocorrelated steering jitter
    line_m: float = 0.15  # std of a slowly wandering lateral offset
    pace: float = 0.03  # std of the per-lap pace factor
    mistakes_per_lap: float = 0.3
    mistake_s: float = 1.2

    @classmethod
    def off(cls) -> "Noise":
        return cls(0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Skill:
    max_speed: float
    lateral_accel: float  # m/s² the speed profile allows in corners
    braking: float
    racing_line: float  # 0 = centreline, 1 = full racing line
    kerbs: bool  # the racing line may run up the kerbs
    noise: Noise
    overtake: bool
    defend: bool


DIFFICULTIES: dict[str, Skill] = {
    "easy": Skill(4.2, 3.0, 4.0, 0.0, False, Noise(0.03, 0.25, 0.05, 0.6), False, False),
    "medium": Skill(5.0, 4.0, 5.0, 0.5, False, Noise(), True, False),
    "hard": Skill(6.0, 5.0, 6.0, 1.0, False, Noise(0.01, 0.06, 0.015, 0.1), True, True),
}


@dataclass(frozen=True)
class Traffic:
    """Another car as a bot sees it: track gap (> 0 ahead), its lateral offset and speed."""

    gap_m: float
    lateral_m: float
    speed: float


def racing_line(track: RaceTrack, *, kerbs: bool, iterations: int = 400) -> np.ndarray:
    """Lateral offset (m, + left) of a minimum-curvature line at every profile station.

    Elastic-band smoothing of the path within the track (plus kerbs when allowed), which pulls
    the line to the outside on entry, the apex in the middle and the outside again on exit.
    """
    g, runoff = track.geometry, track.runoff
    step = 0.25
    stations = np.arange(0.0, g.length_m, step)
    pts = np.array([g.point_at(float(s)) for s in stations])
    normal = np.stack([-np.sin(pts[:, 2]), np.cos(pts[:, 2])], 1)
    widths = np.array([g.width_at(float(s)) for s in stations])  # (right, left)
    segments = np.minimum(np.searchsorted(g.cumulative_s, stations, side="right") - 1, len(runoff.edges) - 1)
    margin = CAR_HALF_WIDTH_M + 0.08
    bounds = widths - margin
    if kerbs:
        for side in (0, 1):
            for i, segment in enumerate(segments):
                bands = runoff.profiles[runoff.edges[segment, side]].bands
                if bands and bands[0][0] in ("flat", "sawtooth"):
                    # two wheels on the kerb: the car centre may sit just inside the white line
                    bounds[i, side] = widths[i, side] - CAR_HALF_WIDTH_M + 0.05
    lo, hi = -bounds[:, 0], bounds[:, 1]
    alpha: np.ndarray = np.zeros(len(stations))
    for _ in range(iterations):
        xy = pts[:, :2] + alpha[:, None] * normal
        mid = (np.roll(xy, 1, 0) + np.roll(xy, -1, 0)) / 2
        alpha = np.clip(alpha + 0.5 * np.einsum("ij,ij->i", mid - xy, normal), lo, hi)
    kernel = np.ones(5) / 5
    alpha = np.convolve(np.r_[alpha[-2:], alpha, alpha[:2]], kernel, mode="valid")
    profile_s = np.arange(len(track.curvature)) * PROFILE_STEP_M
    offsets: np.ndarray = np.interp(profile_s, np.r_[stations, g.length_m], np.r_[alpha, alpha[0]])
    return offsets


def line_curvature(track: RaceTrack, offsets: np.ndarray) -> np.ndarray:
    """Absolute curvature (1/m) of the path that sits `offsets` from the centreline, per profile station."""
    g = track.geometry
    stations = np.arange(len(offsets)) * PROFILE_STEP_M
    xy = np.array([g.point_at(float(s), float(a))[:2] for s, a in zip(stations, offsets, strict=True)])
    step = 5
    a, b, c = np.roll(xy, step, 0), xy, np.roll(xy, -step, 0)
    ab, bc, ca = (np.linalg.norm(p - q, axis=1) for p, q in ((a, b), (b, c), (c, a)))
    cross = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    k = 2 * cross / np.maximum(ab * bc * ca, 1e-9)
    smooth: np.ndarray = np.convolve(np.r_[k[-7:], k, k[:7]], np.ones(15) / 15, mode="valid")
    return smooth


@dataclass
class Expert:
    track: RaceTrack
    skill: Skill = DIFFICULTIES["medium"]
    lateral_offset_m: float = 0.0
    seed: int = 0
    profile: np.ndarray = field(init=False, repr=False)
    line: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.recovering = False
        self.passing = False
        skill = self.skill
        full = racing_line(self.track, kerbs=skill.kerbs) if skill.racing_line > 0 else np.zeros(1)
        base = skill.racing_line * full if skill.racing_line > 0 else np.zeros(len(self.track.curvature))
        self.line = base + (1 - skill.racing_line) * self.lateral_offset_m
        k = line_curvature(self.track, self.line) if skill.racing_line > 0 else self.track.curvature
        self.profile = _speed_profile(k, skill.max_speed, skill.lateral_accel, skill.braking)
        self.rng = np.random.default_rng(self.seed)
        self.steer_jitter = 0.0
        self.wander = 0.0
        self.pace = 1.0
        self.lap = -1
        self.mistake_left_s = 0.0
        self.mistake_kind = ""
        self.pass_side = 0.0  # lateral shift while passing (+ left)
        self.cover = 0.0  # lateral shift while defending

    @property
    def max_speed(self) -> float:
        return self.skill.max_speed

    def _update_noise(self, lap: int) -> None:
        n, rng = self.skill.noise, self.rng
        keep = math.exp(-CONTROL_DT / 0.5)
        self.steer_jitter = keep * self.steer_jitter + math.sqrt(1 - keep * keep) * n.steer_rad * rng.normal()
        keep_line = math.exp(-CONTROL_DT / 4.0)
        self.wander = keep_line * self.wander + math.sqrt(1 - keep_line * keep_line) * n.line_m * rng.normal()
        if lap != self.lap:
            self.lap = lap
            self.pace = float(np.clip(1 + n.pace * rng.normal(), 0.85, 1.08))
        if self.mistake_left_s > 0:
            self.mistake_left_s -= CONTROL_DT
        elif rng.random() < n.mistakes_per_lap * CONTROL_DT * self.skill.max_speed / self.track.length_m:
            self.mistake_left_s = n.mistake_s
            self.mistake_kind = "lockup" if rng.random() < 0.5 else "wide"

    def _recovering(self, station: float, yaw: float, lateral: float) -> bool:
        """Off the road or pointing well away from it: rejoin slowly until back on and lined up."""
        right, left = self.track.geometry.width_at(station)
        error = abs(_heading_error(self.track, station, yaw))
        if lateral < -right or lateral > left or error > RECOVERY_HEADING_RAD:
            self.recovering = True
        elif abs(lateral) < 0.5 * min(right, left) and error < 0.25:
            self.recovering = False
        return self.recovering

    def _offset(self, station: float) -> float:
        return float(self.line[self.track.profile_index(station)])

    def _turn_sign(self, station: float, ahead: float = 3.0) -> float:
        g = self.track.geometry
        turn = (g.point_at(station + ahead)[2] - g.point_at(station)[2] + math.pi) % (2 * math.pi) - math.pi
        return math.copysign(1.0, turn) if abs(turn) > 0.15 else 0.0

    def _traffic(self, station: float, lateral: float, speed: float, target: float, traffic: list[Traffic]):
        """Follow, pass and defend; returns (target speed, lateral shift)."""
        g = self.track.geometry
        right, left = g.width_at(station)
        ahead = [t for t in traffic if 0 < t.gap_m < 12]
        planned = self._offset(station) + self.pass_side
        in_path = [t for t in ahead if min(abs(t.lateral_m - lateral), abs(t.lateral_m - planned)) < 0.38]
        if in_path:
            car = min(in_path, key=lambda t: t.gap_m)
            gap = car.gap_m - 0.58
            safe = 0.3 + 0.35 * speed
            # brake so we can match its speed before closing the gap (v² = u² + 2 a d)
            limit = math.sqrt(max(0.0, car.speed**2 + 2 * self.skill.braking * 0.6 * max(0.0, gap - safe)))
            target = min(target, max(0.3, limit))
            if gap < 0.2:  # nearly touching: drop below its speed straight away
                target = min(target, 0.8 * car.speed)
            turn = self._turn_sign(station, 4.0)
            room_left = left - car.lateral_m
            room_right = car.lateral_m + right
            # on a straight, pass on the side with more room; hard bots also dive down the inside under braking
            side = 0.0 if turn else (1.0 if room_left > room_right else -1.0)
            if turn and self.skill.defend and (room_left if turn > 0 else room_right) > 0.6:
                side = turn
            if side and gap < 1.0:  # already overlapping it: pass on the side we are on, never across it
                side = math.copysign(1.0, lateral - car.lateral_m)
            if self.passing:  # already alongside: commit to the side we picked
                side = math.copysign(1.0, self.pass_side + self._offset(station) - car.lateral_m)
            if side and (room_left if side > 0 else room_right) < PASS_ROOM_M:  # no room there
                other = room_right if side > 0 else room_left
                side = -side if other >= PASS_ROOM_M and gap >= 0.65 else 0.0
                if not side:  # boxed in: give up the pass and fall back to following
                    self.passing = False
                    self.pass_side *= 0.9
            if self.skill.overtake and gap < 3 and car.speed < self.skill.max_speed * self.pace - 0.2 and side:
                self.pass_side = car.lateral_m + side * 0.42 - self._offset(station)  # step out beside it
                self.passing = True
        elif self.pass_side and not any(-1.0 < t.gap_m < 0.8 and abs(t.lateral_m - lateral) < 0.6 for t in traffic):
            self.pass_side *= 0.9  # rejoin the line once clear
            if abs(self.pass_side) < 0.02:
                self.pass_side = 0.0
                self.passing = False
        # a car alongside: hold at least a car's width of lateral room, never squeeze it
        alongside = [t for t in traffic if -0.65 < t.gap_m < 0.65 and abs(t.lateral_m - lateral) < 0.45]
        if alongside:
            near = min(alongside, key=lambda t: abs(t.lateral_m - lateral))
            away = 1.0 if lateral >= near.lateral_m else -1.0
            self.pass_side += away * (0.45 - abs(near.lateral_m - lateral)) * 0.5
            self.pass_side = min(max(self.pass_side, -right - self._offset(station)), left - self._offset(station))
        behind = [t for t in traffic if -2.5 < t.gap_m < 0 and t.speed > speed]
        turn = self._turn_sign(station, 5.0)
        if self.skill.defend and behind and turn:
            self.cover = 0.9 * self.cover + 0.1 * turn * 0.35  # drift to the inside of the next corner
        else:
            self.cover *= 0.9
        return target, self.pass_side + self.cover

    def control(
        self,
        x: float,
        y: float,
        yaw: float,
        speed: float,
        station: float,
        lap: int = 0,
        traffic: list[Traffic] | None = None,
        lateral: float = 0.0,
    ) -> tuple[float, float]:
        self._update_noise(lap)
        g = self.track.geometry
        lookahead = max(0.6, 0.3 * speed + 0.4)
        target_speed = float(self.profile[self.track.profile_index(station)]) * self.pace
        shift = self.wander
        traffic_shift = 0.0
        if traffic:
            target_speed, traffic_shift = self._traffic(station, lateral, speed, target_speed, traffic)
            shift += traffic_shift
        if self.mistake_left_s > 0 and self.mistake_kind == "wide":
            shift -= self._turn_sign(station, 2.0) * 0.5  # drift to the outside of the corner
        elif self.mistake_left_s > 0:
            target_speed *= 0.5
        if self._recovering(station, yaw, lateral):
            lookahead = 1.0
            shift = traffic_shift - self._offset(station + lookahead)  # centreline, clear of cars alongside
            behind = [t for t in traffic or [] if -3.0 < t.gap_m < 0 and t.speed > speed]
            target_speed = min(target_speed, 0.3 if behind else RECOVERY_SPEED_MPS)  # let traffic by first
        s_target = station + lookahead
        right, left = g.width_at(s_target)
        offset = min(max(self._offset(s_target) + shift, -right + 0.1), left - 0.1)
        tx, ty, _ = g.point_at(s_target, offset)
        dx, dy = tx - x, ty - y
        alpha = (math.atan2(dy, dx) - yaw + math.pi) % (2 * math.pi) - math.pi
        steer = math.atan2(2 * WHEELBASE_M * math.sin(alpha), max(math.hypot(dx, dy), 1e-3)) + self.steer_jitter
        steer = min(max(steer, -MAX_STEER_RAD), MAX_STEER_RAD)
        return steer, target_speed


def _heading_error(track: RaceTrack, station: float, yaw: float) -> float:
    return (track.geometry.point_at(station, 0.0)[2] - yaw + math.pi) % (2 * math.pi) - math.pi


def _speed_profile(curvature: np.ndarray, max_speed: float, lateral_accel: float, braking: float) -> np.ndarray:
    v = np.minimum(max_speed, np.sqrt(lateral_accel / np.maximum(curvature, 1e-6)))
    n = len(v)
    for _ in range(2):  # two passes settle the wrap-around at the start line
        for i in range(n - 1, -1, -1):
            v[i] = min(v[i], math.sqrt(v[(i + 1) % n] ** 2 + 2 * braking * PROFILE_STEP_M))
    profile: np.ndarray = v
    return profile


def with_noise(skill: Skill, noise: bool) -> Skill:
    return skill if noise else replace(skill, noise=Noise.off())
