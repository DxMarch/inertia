"""Map-aware opponent drivers ("bots"), like the AI of an F1 game.

Every bot drives the same racing line: a minimum-curvature path through the road's width (wide
on entry, the apex, wide on exit), stored as a smooth path with its heading and curvature. A bot
steers along it with curvature feed-forward plus heading and cross-track feedback, at a speed
profile limited by its cornering grip, braking and acceleration. There is one level of bot; each
car gets its own top speed, grip and braking, a lap-to-lap pace, a slightly wandering line and a
rare small mistake. In traffic a bot follows at a time gap, pulls out to pass a slower car on the
side with room (the inside before a corner), never moves onto a car that is alongside, and gives
up a pass that isn't working. After a spin it turns round slowly and rejoins.
"""

import math
from dataclasses import dataclass, field, replace

import numpy as np

from inertia.racesim.track import RaceTrack

WHEELBASE_M = 0.33
MAX_STEER_RAD = 0.4189
CONTROL_DT = 0.05
CAR_HALF_WIDTH_M = 0.155
BODY_M = 0.58  # car length: closer than this along the track and the cars overlap
CLEAR_M = 0.5  # centre-to-centre room beside a car: one car width (0.31 m) plus room for yaw
LINE_MARGIN_M = 0.36  # the racing line keeps the car's centre this far inside the road edge
EDGE_MARGIN_M = 0.34  # a car off its line for traffic may come this close to the edge
PATH_STEP_M = 0.1
RECOVERY_SPEED_MPS = 1.5  # turning round and rejoining after a spin
RECOVERY_HEADING_RAD = 1.2  # off the road and pointing this far from the line: rejoin slowly
SPIN_HEADING_RAD = 2.0  # on the road only a real spin counts, not a car turning in to a hairpin
OFF_ROAD_SPEED_MPS = 3.0
ACCELERATION_MPS2 = 5.0
PREVIEW_S = 0.15  # the steering looks this far ahead in time
UNDERSTEER = 0.004  # extra steering (rad) per m/s² of cornering
OFFLINE_GRIP = 0.7  # share of the cornering and braking grip used away from the racing line
LANE_CHANGE_MPS = 1.2  # moving across the road: a lane change, not a swerve
LANE_CHANGE_MPS2 = 3.0
OFF_AIM_M = 0.4  # further than this from its aim, the car's aim moves to it
APPROACH_M, APPROACH_S = 1.5, 0.45  # distance over which a car off its aim steers back on to it
HEADING_GAIN, HEADING_GAIN_MPS = 1.2, 5.0  # steering per radian of heading error, lower at speed
GRIP_MPS2 = 10.0  # steering is capped at the lock that asks for this much lateral acceleration
LOOK_AHEAD_S = 1.2  # how far ahead a car off the racing line looks for the road narrowing beside it
CRAWL_MPS = 1.0  # backing out of a squeeze never means stopping on the track
PASS_TIMEOUT_S = 6.0  # a pass that hasn't got alongside by then is given up
PASS_COOLDOWN_S = 2.5


@dataclass(frozen=True)
class Noise:
    steer_rad: float = 0.004  # std of an autocorrelated steering jitter
    line_m: float = 0.05  # std of a slowly wandering lateral offset
    pace: float = 0.01  # std of the per-lap pace factor
    mistakes_per_lap: float = 0.08
    mistake_s: float = 1.0
    talent: float = 0.025  # std of each bot's own top speed, corner grip and braking factors

    @classmethod
    def off(cls) -> "Noise":
        return cls(0.0, 0.0, 0.0, 0.0, talent=0.0)


@dataclass(frozen=True)
class Skill:
    max_speed: float
    lateral_accel: float  # m/s² the speed profile allows in corners
    braking: float  # m/s² the speed profile brakes at
    noise: Noise = Noise()


BOT_SKILL = Skill(7.0, 5.5, 5.0)  # the one bot level


@dataclass(frozen=True)
class Traffic:
    """Another car as a bot sees it: track gap (> 0 ahead), its lateral offset and speed."""

    gap_m: float
    lateral_m: float
    speed: float
    car: int = -1  # which car it is, so a pass stays on the car it started on


@dataclass(frozen=True)
class Line:
    """The racing line as a closed path sampled every PATH_STEP_M metres."""

    xy: np.ndarray
    heading: np.ndarray
    curvature: np.ndarray  # signed, + = turning left
    station: np.ndarray  # centreline station of every point, increasing
    lateral: np.ndarray  # offset of every point from the centreline (+ left)
    room: np.ndarray  # road beside every point, as (right, left) distances to the edges

    def index(self, station: float, x: float, y: float, length_m: float) -> int:
        """The path point nearest (x, y), searched around the car's centreline station."""
        n = len(self.xy)
        guess = int(np.searchsorted(self.station, station % length_m)) % n
        window = (guess + np.arange(-25, 26)) % n
        d = self.xy[window] - (x, y)
        return int(window[int(np.argmin(np.einsum("ij,ij->i", d, d)))])


_LINES: dict[tuple, Line] = {}


def racing_line(track: RaceTrack) -> Line:
    """The minimum-curvature line through the road: wide on entry, the apex, wide again on exit."""
    key = (track.name, round(track.geometry.length_m, 3))
    if key not in _LINES:
        _LINES[key] = _build_line(track)
    return _LINES[key]


def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing of a closed loop of samples (rows)."""
    half = max(1, int(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate([values[-half:], values, values[:half]])
    if values.ndim == 1:
        return np.convolve(padded, kernel, mode="valid")
    return np.stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(values.shape[1])], 1)


def _resample(xy: np.ndarray, step: float) -> np.ndarray:
    closed = np.r_[xy, xy[:1]]
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    at = np.linspace(0.0, arc[-1], max(8, round(arc[-1] / step)), endpoint=False)
    return np.stack([np.interp(at, arc, closed[:, 0]), np.interp(at, arc, closed[:, 1])], 1)


def _build_line(track: RaceTrack, iterations: int = 20000) -> Line:
    g = track.geometry
    count = max(8, round(g.length_m))
    stations = np.arange(count) * g.length_m / count  # about a metre apart
    pts = np.array([g.point_at(float(s)) for s in stations])
    centre = _smooth(pts[:, :2], 0.6)  # a hairpin surveyed as one sharp kink becomes a short arc
    tangent = np.roll(centre, -1, 0) - np.roll(centre, 1, 0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], 1)
    # the narrowest the road gets within half a metre, so the line clears kinks in the edges too
    widths = np.min([[g.width_at(float(s + d)) for s in stations] for d in (-0.5, 0.0, 0.5)], axis=0)
    room = np.maximum(widths - LINE_MARGIN_M, 0.02)  # (right, left)
    lo, hi = -room[:, 0], room[:, 1]
    alpha: np.ndarray = np.zeros(count)
    for _ in range(iterations):  # gradient descent on the summed squared bend of the path
        xy = centre + alpha[:, None] * normal
        bend = np.roll(xy, 1, 0) + np.roll(xy, -1, 0) - 2 * xy
        grad = np.roll(bend, 1, 0) + np.roll(bend, -1, 0) - 2 * bend
        alpha = np.clip(alpha - 0.04 * np.einsum("ij,ij->i", grad, normal), lo, hi)
    xy = _resample(_smooth(_resample(centre + alpha[:, None] * normal, PATH_STEP_M), 3.0), PATH_STEP_M)
    step = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
    heading = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    turn = np.roll(heading, -1) - np.roll(heading, 1)
    turn = (turn + math.pi) % (2 * math.pi) - math.pi
    spacing = np.linalg.norm(step, axis=1)
    curvature = _smooth(turn / np.maximum(spacing, 1e-9), 3.0)
    # start the path at the start line, and find every point's place on the centreline
    first = int(np.argmin(np.linalg.norm(xy - np.array(g.point_at(0.0)[:2]), axis=1)))
    nearest = (np.arange(len(xy)) * count // len(xy)) % count  # the survey station each point came from
    beside = np.stack([widths[nearest, 0] + alpha[nearest], widths[nearest, 1] - alpha[nearest]], 1)
    xy, heading, curvature, beside = (np.roll(a, -first, 0) for a in (xy, heading, curvature, beside))
    station, lateral = np.zeros(len(xy)), np.zeros(len(xy))
    segment = None
    for i, (x, y) in enumerate(xy):
        p = g.project(float(x), float(y), segment)
        segment = p.segment_index
        station[i], lateral[i] = p.s_m, p.lateral_m
    station[: len(xy) // 4][station[: len(xy) // 4] > g.length_m / 2] = 0.0  # just before the line
    station[-len(xy) // 4 :][station[-len(xy) // 4 :] < g.length_m / 2] = g.length_m
    station = np.maximum.accumulate(station)
    heading = (heading + math.pi) % (2 * math.pi) - math.pi
    return Line(xy, heading, curvature, station, lateral, _smooth(beside, 5.0))


def speed_profile(curvature: np.ndarray, max_speed: float, lateral_accel: float, braking: float) -> np.ndarray:
    """Speed at every path point: grip in the corners, braking into them and accelerating out."""
    v = np.minimum(max_speed, np.sqrt(lateral_accel / np.maximum(np.abs(curvature), 1e-6)))
    n = len(v)
    for _ in range(2):  # two passes settle the wrap-around at the start line
        for i in range(n - 1, -1, -1):
            v[i] = min(v[i], math.sqrt(v[(i + 1) % n] ** 2 + 2 * braking * PATH_STEP_M))
        for i in range(n):
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * ACCELERATION_MPS2 * PATH_STEP_M))
    profile: np.ndarray = v
    return profile


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Expert:
    track: RaceTrack
    skill: Skill = BOT_SKILL
    seed: int = 0
    profile: np.ndarray = field(init=False, repr=False)  # target speed at every path point

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        talent = np.clip(1 + self.skill.noise.talent * self.rng.normal(size=3), 0.93, 1.07)
        self.skill = skill = replace(
            self.skill,
            max_speed=self.skill.max_speed * float(talent[0]),
            lateral_accel=self.skill.lateral_accel * float(talent[1]),
            braking=self.skill.braking * float(talent[2]),
        )
        self.path = path = racing_line(self.track)
        self.profile = speed_profile(path.curvature, skill.max_speed, skill.lateral_accel, skill.braking)
        # off the racing line the corner is tighter and the car is still moving across the road
        self.offline = speed_profile(
            path.curvature, skill.max_speed, OFFLINE_GRIP * skill.lateral_accel, OFFLINE_GRIP * skill.braking
        )
        self.shift_rate = 0.0
        self.recovering = False
        self.steer_jitter = 0.0
        self.wander = 0.0
        self.pace = 1.0
        self.lap = -1
        self.mistake_left_s = 0.0
        self.shift: float | None = None  # where we aim, as an offset from the racing line (m, + left)
        self.pass_car = -1  # the car being passed
        self.pass_dir = 0.0  # side we are passing the car ahead on (+ left), 0 = not passing
        self.pass_s = 0.0
        self.pass_cooldown_s = 0.0
        self.following = False
        self.cover = 0.0  # lateral shift while defending
        self.integral = 0.0
        self.tracking_error = 0.0  # how far the car is from where it aims (m, + left)

    @property
    def max_speed(self) -> float:
        return self.skill.max_speed

    def _update_noise(self, lap: int) -> None:
        n, rng = self.skill.noise, self.rng
        keep = math.exp(-CONTROL_DT / 0.5)
        self.steer_jitter = keep * self.steer_jitter + math.sqrt(1 - keep * keep) * n.steer_rad * rng.normal()
        keep_line = math.exp(-CONTROL_DT / 6.0)
        self.wander = keep_line * self.wander + math.sqrt(1 - keep_line * keep_line) * n.line_m * rng.normal()
        if lap != self.lap:
            self.lap = lap
            self.pace = float(np.clip(1 + n.pace * rng.normal(), 0.96, 1.03))
        if self.mistake_left_s > 0:
            self.mistake_left_s -= CONTROL_DT
        elif rng.random() < n.mistakes_per_lap * CONTROL_DT * self.skill.max_speed / self.track.length_m:
            self.mistake_left_s = n.mistake_s

    def _corner_ahead(self, i: int, ahead_m: float) -> float:
        """Side (+ left) of the next real corner within `ahead_m` of path point `i`, or 0."""
        n = len(self.profile)
        k = self.path.curvature[(i + np.arange(0, int(ahead_m / PATH_STEP_M), 3)) % n]
        tight = np.nonzero(np.abs(k) > 0.12)[0]
        return float(np.sign(k[tight[0]])) if len(tight) else 0.0

    def _bounds(self, i: int, speed: float) -> tuple[float, float]:
        """How far right and left of the racing line the car may aim. The line runs out to the road
        edge at every apex and exit, so this looks ahead: a car beside the line is back on it by then."""
        ahead = (i + np.arange(0, int(LOOK_AHEAD_S * max(speed, 2.0) / PATH_STEP_M) + 1, 5)) % len(self.profile)
        room = self.path.room[ahead].min(axis=0)
        return min(0.0, EDGE_MARGIN_M - float(room[0])), max(0.0, float(room[1]) - EDGE_MARGIN_M)

    def _recovering(self, heading_error: float, on_road: bool) -> bool:
        """Spun (pointing well away from the line): rejoin slowly until back on the road and lined up."""
        if abs(heading_error) > (SPIN_HEADING_RAD if on_road else RECOVERY_HEADING_RAD):
            self.recovering = True
        elif on_road and abs(heading_error) < 0.5:
            self.recovering = False
        return self.recovering

    def _traffic(
        self, i: int, here: float, lateral: float, speed: float, target: float, traffic: list[Traffic]
    ) -> tuple[float, float]:
        """Follow, pass and defend; returns (target speed, where to aim). Everything sideways is
        measured from the racing line (+ left): the car is at `here`, and 0 is the line itself."""
        # the line crosses the road through a corner, so each car is measured from the line where it is
        n, line = len(self.profile), self.path.lateral
        traffic = [
            replace(
                t,
                lateral_m=here
                + (t.lateral_m - lateral)
                - float(line[(i + int(min(max(t.gap_m, -8.0), 8.0) / PATH_STEP_M)) % n] - line[i]),
            )
            for t in traffic
        ]
        lateral = here
        lo, hi = self._bounds(i, speed)
        free = target
        self.pass_cooldown_s = max(0.0, self.pass_cooldown_s - CONTROL_DT)
        ahead = [t for t in traffic if 0 < t.gap_m < 3 + 1.5 * speed]
        # the car being passed, while it is level with us or just ahead
        rival = min(
            (t for t in traffic if t.car == self.pass_car and -BODY_M - 0.3 < t.gap_m < 5),
            key=lambda t: abs(t.gap_m),
            default=None,
        )
        if self.pass_dir:
            self.pass_s += CONTROL_DT
            if rival is None or rival.gap_m < -BODY_M - 0.2:
                self.pass_dir = 0.0  # cleared it
            elif self.pass_s > PASS_TIMEOUT_S and rival.gap_m > 0.4:
                self.pass_dir, self.pass_cooldown_s = 0.0, PASS_COOLDOWN_S  # not getting by: tuck back in
        desired = self.wander + self.cover
        if self.pass_dir and rival is not None:
            desired = rival.lateral_m + self.pass_dir * (CLEAR_M + 0.1)
        desired = min(max(desired, lo), hi)
        reach = CLEAR_M - 0.05 + (0.08 if self.following else 0.0)  # hysteresis: no brake/throttle chatter
        # a car ahead is in our way if we are behind it now, or will be where we are heading
        # (the car being passed only blocks us until we are out from behind it)
        in_path = [
            t
            for t in ahead
            if abs(t.lateral_m - lateral) < reach
            or (
                (t is not rival or not self.pass_dir)
                and t.gap_m > BODY_M + 0.15  # a car level with us is kept beside us below, not braked for
                and abs(t.lateral_m - desired) < reach
            )
        ]
        self.following = bool(in_path)
        if in_path:
            car = min(in_path, key=lambda t: t.gap_m)
            gap = car.gap_m - BODY_M
            safe = 0.25 + 0.25 * speed
            # it will slow for the corner it is heading into, so plan on its corner speed
            lead = min(car.speed, float(self.profile[(i + int((car.gap_m + 1.0) / PATH_STEP_M)) % n]))
            if gap > safe:
                limit = math.sqrt(lead**2 + 2 * 0.6 * self.skill.braking * (gap - safe))
            else:  # too close: drop a little below its speed until the gap is back
                limit = max(0.0, lead - 3.0 * (safe - gap))
            target = min(target, limit)
            held_up = car.speed < free - 0.25 or car.speed < 0.6 * free
            if not self.pass_dir and not self.pass_cooldown_s and held_up and gap < 1.0 + 0.4 * speed:
                self.pass_dir, self.pass_car = self._pass_side(i, car, lo, hi, traffic), car.car
                self.pass_s = 0.0
        # never steer into a car that is level with us: stay on our side of it, a car's width away
        floor, ceiling = -math.inf, math.inf
        for t in traffic:
            if abs(t.gap_m) < BODY_M + 0.15:
                apart = lateral - t.lateral_m
                side = math.copysign(1.0, apart) if abs(apart) > 0.05 else (self.pass_dir or 1.0)
                if side > 0:
                    floor = max(floor, t.lateral_m + CLEAR_M)
                else:
                    ceiling = min(ceiling, t.lateral_m - CLEAR_M)
        if floor > ceiling:  # squeezed between two cars: hold the middle and drop back
            desired = 0.5 * (floor + ceiling)
            level = [t.speed for t in traffic if 0 <= t.gap_m < BODY_M + 0.15]
            if level:
                target = min(target, max(0.85 * min(level), CRAWL_MPS))
            self.pass_dir = 0.0
        else:
            desired = min(max(desired, floor), ceiling)
            if desired < lo - 0.1 or desired > hi + 0.1:  # no road left beside it: ease off and drop behind
                target = min(target, max(0.9 * speed, CRAWL_MPS))
        behind = [t for t in traffic if -2.5 < t.gap_m < -BODY_M and t.speed > speed + 0.2]
        turn = self._corner_ahead(i, 8.0)
        if behind and turn and not self.pass_dir:
            self.cover += 0.08 * (turn * 0.3 - self.cover)  # drift to the inside of the next corner
        else:
            self.cover *= 0.95
        return target, desired

    def _pass_side(self, i: int, car: Traffic, lo: float, hi: float, traffic: list[Traffic]) -> float:
        """Which side to pass `car` on (+ left), or 0 if there is no room on either."""
        room = {1.0: hi - car.lateral_m, -1.0: car.lateral_m - lo}
        for other in traffic:  # a second car beside or just ahead of it closes that side
            if other is not car and -1.0 < other.gap_m - car.gap_m < 2.5:
                apart = other.lateral_m - car.lateral_m
                side = 1.0 if apart > 0 else -1.0
                room[side] = min(room[side], abs(apart) - CLEAR_M)
        open_sides = [side for side in (1.0, -1.0) if room[side] >= CLEAR_M + 0.05]
        if not open_sides:
            return 0.0
        inside = self._corner_ahead(i, 12.0)
        if inside in open_sides:
            return inside  # down the inside into the corner
        return max(open_sides, key=lambda side: room[side])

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
        path, n = self.path, len(self.profile)
        i = path.index(station, x, y, self.track.length_m)
        normal = (-math.sin(path.heading[i]), math.cos(path.heading[i]))
        error = (x - path.xy[i, 0]) * normal[0] + (y - path.xy[i, 1]) * normal[1]  # + = left of the line
        heading_error = _wrap(yaw - float(path.heading[i]))
        target_speed = float(self.profile[i]) * self.pace
        desired = self.wander  # where to aim, measured from the racing line
        if traffic:
            target_speed, desired = self._traffic(i, error, lateral, speed, target_speed, traffic)
        if self.mistake_left_s > 0:  # a small error: a lift, running a little wide of the line
            desired -= 0.25 * self._corner_ahead(i, 3.0)
            target_speed *= 0.9
        right, left = (float(w) for w in path.room[i])
        on_road = -right < error < left
        if self.shift is None:  # the first tick: start from where the car is (its grid slot)
            self.shift = error
        # move across the road gently, faster at speed: a lane change, not a swerve
        lo, hi = self._bounds(i, speed)
        desired = min(max(desired, lo), hi)
        want = min(max(2.0 * (desired - self.shift), -LANE_CHANGE_MPS), LANE_CHANGE_MPS)
        step = LANE_CHANGE_MPS2 * CONTROL_DT
        self.shift_rate = min(max(want, self.shift_rate - step), self.shift_rate + step)
        self.shift += self.shift_rate * CONTROL_DT
        # the line runs out to the road edge at every apex and exit: an aim beside it must stay on the road
        # the hard limit is the road beside the car now; a car put down off its aim eases back instead
        self.shift = min(max(self.shift, min(0.0, 0.2 - right)), max(0.0, left - 0.2))
        if abs(error - self.shift) > OFF_AIM_M:  # put down or slid well off our aim: come back from here
            self.shift = error - math.copysign(OFF_AIM_M, error - self.shift)
        self.tracking_error = error - self.shift
        if self._recovering(heading_error, on_road):
            j = (i + int(1.2 / PATH_STEP_M)) % n  # steer for the line a little way up the road
            dx, dy = path.xy[j, 0] - x, path.xy[j, 1] - y
            alpha = _wrap(math.atan2(dy, dx) - yaw)
            steer = math.atan2(2 * WHEELBASE_M * math.sin(alpha), max(math.hypot(dx, dy), 1e-3))
            steer = math.copysign(MAX_STEER_RAD, alpha) if abs(alpha) > 1.0 else steer
            self.shift, self.shift_rate = error, 0.0
            return min(max(steer, -MAX_STEER_RAD), MAX_STEER_RAD), min(target_speed, RECOVERY_SPEED_MPS)
        # off the racing line the corners are tighter: blend down to the slower off-line speeds
        off_line = min(1.0, max(0.0, (max(abs(self.shift), abs(self.tracking_error)) - 0.1) / 0.3))
        target_speed = min(
            target_speed, (float(self.profile[i]) * (1 - off_line) + float(self.offline[i]) * off_line) * self.pace
        )
        if abs(self.tracking_error) > 0.2:  # sliding off the aim: lift until the car is back on it
            target_speed *= 1.0 - min(0.3, abs(self.tracking_error) - 0.2)
        if not on_road:  # ran wide but still pointing the right way: ease back on
            target_speed = min(target_speed, OFF_ROAD_SPEED_MPS)
        # Feed-forward for the bend the car is about to reach (steering and yaw lag) plus its understeer,
        # then heading and cross-track feedback with a small integral for what the feed-forward misses.
        v = max(speed, 0.0)
        k = float(path.curvature[(i + int(PREVIEW_S * v / PATH_STEP_M)) % n])
        self.integral = min(max(self.integral + 0.3 * self.tracking_error * CONTROL_DT, -0.08), 0.08)
        steer = math.atan(WHEELBASE_M * k) + UNDERSTEER * k * v * v
        # aim back at the line at a shallow angle, never straight across the road
        approach = -math.atan(self.tracking_error / max(APPROACH_M, APPROACH_S * v))
        feedback = min(HEADING_GAIN, HEADING_GAIN_MPS / max(v, 1.0)) * (heading_error - approach)
        steer -= min(max(feedback, -0.5), 0.5) + self.integral
        steer += self.steer_jitter
        # more lock than the tyres can use only makes the car slide: a correction at speed is a small one
        grip = math.atan(WHEELBASE_M * GRIP_MPS2 / max(v, 1.0) ** 2)
        steer = min(max(steer, -grip), grip)
        return min(max(steer, -MAX_STEER_RAD), MAX_STEER_RAD), target_speed


def with_noise(skill: Skill, noise: bool) -> Skill:
    return skill if noise else replace(skill, noise=Noise.off())
