"""Map-aware opponent drivers ("bots"), like the AI of an F1 game.

A bot follows a minimum-curvature racing line (outside-apex-outside, using kerbs where the map
has them) as a lateral offset from the centreline. Its speed comes from a grip-limited profile
along that line. Noise gives each bot its own top speed, grip and braking, and adds steering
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
CLEAR_M = 0.55  # centre-to-centre room beside a car: one car width (0.31 m) plus room for yaw
BODY_M = 0.58  # car length: closer than this along the track and the cars overlap
EDGE_MARGIN_M = 0.15
LATERAL_RATE_MPS = 1.6  # fastest a bot moves across the road for traffic
RECOVERY_HEADING_RAD = 1.2  # a spin, not just a car turning in hard
OFF_ROAD_SPEED_MPS = 3.0


@dataclass(frozen=True)
class Noise:
    steer_rad: float = 0.02  # std of an autocorrelated steering jitter
    line_m: float = 0.15  # std of a slowly wandering lateral offset
    pace: float = 0.03  # std of the per-lap pace factor
    mistakes_per_lap: float = 0.3
    mistake_s: float = 1.2
    talent: float = 0.04  # std of each bot's own top speed, corner grip and braking factors

    @classmethod
    def off(cls) -> "Noise":
        return cls(0.0, 0.0, 0.0, 0.0, talent=0.0)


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


BOT_SKILL = Skill(6.0, 5.0, 6.0, 1.0, False, Noise(0.01, 0.06, 0.015, 0.1), True, True)  # the one bot level


@dataclass(frozen=True)
class Traffic:
    """Another car as a bot sees it: track gap (> 0 ahead), its lateral offset and speed."""

    gap_m: float
    lateral_m: float
    speed: float


def racing_line(track: RaceTrack, *, kerbs: bool, iterations: int = 20000) -> np.ndarray:
    """Lateral offset (m, + left) of a minimum-curvature line at every profile station.

    Gradient descent on the summed squared curvature (second differences) of the path, kept inside
    the track (plus kerbs when allowed): wide on entry, the apex in the middle, wide again on exit.
    """
    key = (track.name, round(track.geometry.length_m, 3), kerbs, iterations)
    if key not in _LINES:
        _LINES[key] = _min_curvature_line(track, kerbs=kerbs, iterations=iterations)
    return _LINES[key].copy()


_LINES: dict[tuple, np.ndarray] = {}


def _min_curvature_line(track: RaceTrack, *, kerbs: bool, iterations: int) -> np.ndarray:
    g, runoff = track.geometry, track.runoff
    step = 1.0
    stations = np.arange(0.0, g.length_m, step)
    pts = np.array([g.point_at(float(s)) for s in stations])
    normal = np.stack([-np.sin(pts[:, 2]), np.cos(pts[:, 2])], 1)
    widths = np.array([g.width_at(float(s)) for s in stations])  # (right, left)
    segments = np.minimum(np.searchsorted(g.cumulative_s, stations, side="right") - 1, len(runoff.edges) - 1)
    margin = CAR_HALF_WIDTH_M + 0.15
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
        bend = np.roll(xy, 1, 0) + np.roll(xy, -1, 0) - 2 * xy
        grad = np.roll(bend, 1, 0) + np.roll(bend, -1, 0) - 2 * bend  # gradient of the summed squared bend
        alpha = np.clip(alpha - 0.04 * np.einsum("ij,ij->i", grad, normal), lo, hi)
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
    skill: Skill = BOT_SKILL
    lateral_offset_m: float = 0.0
    seed: int = 0
    profile: np.ndarray = field(init=False, repr=False)
    line: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.recovering = False
        self.rng = np.random.default_rng(self.seed)
        talent = np.clip(1 + self.skill.noise.talent * self.rng.normal(size=3), 0.9, 1.1)
        self.skill = skill = replace(
            self.skill,
            max_speed=self.skill.max_speed * float(talent[0]),
            lateral_accel=self.skill.lateral_accel * float(talent[1]),
            braking=self.skill.braking * float(talent[2]),
        )
        full = racing_line(self.track, kerbs=skill.kerbs) if skill.racing_line > 0 else np.zeros(1)
        base = skill.racing_line * full if skill.racing_line > 0 else np.zeros(len(self.track.curvature))
        self.line = base + (1 - skill.racing_line) * self.lateral_offset_m
        k = line_curvature(self.track, self.line) if skill.racing_line > 0 else self.track.curvature
        self.profile = _speed_profile(k, skill.max_speed, skill.lateral_accel, skill.braking)
        self.steer_jitter = 0.0
        self.wander = 0.0
        self.pace = 1.0
        self.lap = -1
        self.mistake_left_s = 0.0
        self.mistake_kind = ""
        self.pass_dir = 0.0  # side we are passing the car ahead on (+ left), 0 = not passing
        self.shift = 0.0  # current lateral shift from the racing line for traffic
        self.following = False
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

    def _road_error(self, station: float, yaw: float, back: float, ahead: float) -> float:
        """Heading error to the road's direction from `station + back` to `station + ahead`."""
        ax, ay, _ = self.track.geometry.point_at(station + back, 0.0)
        bx, by, _ = self.track.geometry.point_at(station + ahead, 0.0)
        return abs((math.atan2(by - ay, bx - ax) - yaw + math.pi) % (2 * math.pi) - math.pi)

    def _recovering(self, station: float, yaw: float, lateral: float) -> bool:
        """Spun (pointing well away from the road): rejoin slowly until back on and lined up."""
        right, left = self.track.geometry.width_at(station)
        # the road's direction over 2 m, so a hairpin surveyed as a sharp kink doesn't look like a spin
        # several chords, as at a hairpin surveyed as a kink a car mid-turn points between entry and exit
        error = min(
            self._road_error(station, yaw, back, ahead) for back, ahead in ((-1.0, 1.0), (0.0, 3.0), (-3.0, 3.0))
        )
        if error > RECOVERY_HEADING_RAD:
            self.recovering = True
        elif -right < lateral < left and error < 0.5:  # back on the road and lined up
            self.recovering = False
        return self.recovering

    def _offset(self, station: float) -> float:
        return float(self.line[self.track.profile_index(station)])

    def _turn_sign(self, station: float, ahead: float = 3.0) -> float:
        g = self.track.geometry
        turn = (g.point_at(station + ahead)[2] - g.point_at(station)[2] + math.pi) % (2 * math.pi) - math.pi
        return math.copysign(1.0, turn) if abs(turn) > 0.15 else 0.0

    def _traffic(self, station: float, lateral: float, speed: float, target: float, traffic: list[Traffic]):
        """Follow, pass and defend; returns (target speed, lateral shift from the racing line)."""
        right, left = self.track.geometry.width_at(station)
        lo, hi = -right + EDGE_MARGIN_M, left - EDGE_MARGIN_M
        line = self._offset(station)
        ahead = [t for t in traffic if 0 < t.gap_m < 12]
        # the car being passed: the nearest one level with us or just ahead
        rival = min((t for t in traffic if -BODY_M < t.gap_m < 4), key=lambda t: abs(t.gap_m), default=None)
        if self.pass_dir and (rival is None or rival.gap_m < -BODY_M):
            self.pass_dir = 0.0  # cleared it
        desired = line + self.cover
        if self.pass_dir and rival is not None:  # clear every car we are passing, not just the nearest
            passing = [t.lateral_m for t in traffic if -BODY_M < t.gap_m < 4]
            edge = max(passing) if self.pass_dir > 0 else min(passing)
            desired = edge + self.pass_dir * (CLEAR_M + 0.1)
        reach = CLEAR_M + (0.1 if self.following else 0.0)  # hysteresis: no brake/throttle chatter
        # the car being passed only blocks us until we are out from behind it
        in_path = [
            t
            for t in ahead
            if abs(t.lateral_m - lateral) < reach
            or (t is not rival or not self.pass_dir)
            and abs(t.lateral_m - desired) < reach
        ]
        self.following = bool(in_path)
        if in_path:
            car = min(in_path, key=lambda t: t.gap_m)
            gap = car.gap_m - BODY_M
            safe = 0.3 + 0.35 * speed
            # it brakes for the corner it is heading into, so plan on its corner speed (v² = u² + 2 a d)
            lead = min(car.speed, float(self.profile[self.track.profile_index(station + car.gap_m + 1.0)]))
            limit = math.sqrt(max(0.0, lead**2 + 2 * self.skill.braking * 0.6 * max(0.0, gap - safe)))
            target = min(target, max(0.3 if gap > safe else 0.0, limit))
            if gap < 0.2:  # nearly touching: drop below its speed straight away
                target = min(target, 0.8 * car.speed)
            if (
                not self.pass_dir
                and self.skill.overtake
                and gap < 3
                and car.speed < self.skill.max_speed * self.pace - 0.2
            ):
                room_left, room_right = hi - car.lateral_m, car.lateral_m - lo
                turn = self._turn_sign(station, 4.0)
                if turn and self.skill.defend:  # dive down the inside under braking
                    side = turn
                elif turn:
                    side = 0.0
                else:
                    side = 1.0 if room_left > room_right else -1.0
                if side and (room_left if side > 0 else room_right) >= CLEAR_M:
                    self.pass_dir = side
        # never steer into a car that is level with us: stay on our side of it, a car's width away,
        # even if that means staying wide off the road until it has gone
        floor, ceiling = -math.inf, math.inf
        for t in traffic:
            if abs(t.gap_m) < BODY_M + 0.05:
                apart = lateral - t.lateral_m
                side = math.copysign(1.0, apart) if abs(apart) > 0.05 else (self.pass_dir or 1.0)
                if side > 0:
                    floor = max(floor, t.lateral_m + CLEAR_M)
                else:
                    ceiling = min(ceiling, t.lateral_m - CLEAR_M)
        if floor > ceiling:  # squeezed between two cars: hold the middle and drop back
            desired = 0.5 * (floor + ceiling)
            level = [t.speed for t in traffic if 0 < t.gap_m < BODY_M + 0.05]
            if level:
                target = min(target, 0.8 * min(level))
            self.pass_dir = 0.0
        else:
            desired = min(max(min(max(desired, lo), hi), floor), ceiling)  # the cars win over the road edges
        step = LATERAL_RATE_MPS * CONTROL_DT
        shift = min(max(desired - line, self.shift - step), self.shift + step)
        self.shift = min(max(shift, floor - line), ceiling - line) if floor <= ceiling else desired - line
        behind = [t for t in traffic if -2.5 < t.gap_m < 0 and t.speed > speed]
        turn = self._turn_sign(station, 5.0)
        if self.skill.defend and behind and turn:
            self.cover = 0.9 * self.cover + 0.1 * turn * 0.35  # drift to the inside of the next corner
        else:
            self.cover *= 0.9
        return target, self.shift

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
        right, left = g.width_at(station)
        if self._recovering(station, yaw, lateral):
            lookahead = 1.0
            shift = traffic_shift - self._offset(station + lookahead)  # centreline, clear of cars alongside
            behind = [t for t in traffic or [] if -3.0 < t.gap_m < 0 and t.speed > speed]
            target_speed = min(target_speed, 0.3 if behind else RECOVERY_SPEED_MPS)  # let traffic by first
        elif not -right < lateral < left:  # ran wide but still pointing the right way: ease back on
            target_speed = min(target_speed, OFF_ROAD_SPEED_MPS)
        s_target = station + lookahead
        right, left = g.width_at(s_target)
        raw = self._offset(s_target) + shift
        offset = min(max(raw, -right + 0.1), left - 0.1)
        if traffic_shift * (raw - offset) > 0:
            offset = raw  # a car alongside keeps us wide: its clearance wins over the road edge
        tx, ty, _ = g.point_at(s_target, offset)
        dx, dy = tx - x, ty - y
        alpha = (math.atan2(dy, dx) - yaw + math.pi) % (2 * math.pi) - math.pi
        steer = math.atan2(2 * WHEELBASE_M * math.sin(alpha), max(math.hypot(dx, dy), 1e-3)) + self.steer_jitter
        steer = min(max(steer, -MAX_STEER_RAD), MAX_STEER_RAD)
        return steer, target_speed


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
