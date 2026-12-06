"""Follow a precomputed racing line on a known circuit.

The observation has no position, so we track the car's pose on the map:
dead reckoning from measured speed and our own steering (kinematic bicycle),
corrected every tick by matching road edges seen by the camera to the map edges.
Steering is pure pursuit on the racing line; target speed comes from the line's
speed profile.
"""

import math

import numpy as np
from simulation.grand_prix.policy import Action, Observation

from inertia.racing_line.edges import RoadRuns, associate, predict_edges, road_runs
from inertia.racing_line.track import Track

WHEELBASE_M = 0.33
MAX_STEER_RAD = 0.4
STEER_RATE = 3.2  # rad/s, the simulator's steering velocity limit
CONTROL_DT = 0.05  # s per tick (20 Hz)
UNDERSTEER = 0.011  # yaw rate = kinematic rate / (1 + UNDERSTEER·v²), fitted on local laps
# Odometry noise per metre travelled (car-frame forward, left, yaw) and per tick.
ODOMETRY_NOISE_PER_M = np.array([0.012, 0.02, 0.012])
ODOMETRY_NOISE_PER_TICK = np.array([0.003, 0.01, 0.01])
# Camera rows are correlated, so each counts for less than an independent sample.
CAMERA_SIGMA_SCALE = 3.0
MAX_STEP = np.array([0.5, 0.25, 0.15])


class PoseTracker:
    """Map-frame pose estimate (x, y, yaw) with a covariance kept in the car frame."""

    def __init__(self, track: Track, s_m: float = 0.0, lateral_m: float = 0.0) -> None:
        self.track = track
        i = track.index(s_m)
        self.x = float(track.cx[i] + track.nx[i] * lateral_m)
        self.y = float(track.cy[i] + track.ny[i] * lateral_m)
        self.yaw = math.atan2(track.ty[i], track.tx[i])
        self.index = i
        self.steer = 0.0
        self.matched = 0
        self.residual = 0.0
        self.inset = 0.1
        self.cov = np.diag([0.3, 0.1, 0.05]) ** 2
        self.reacquire_every = 4  # ticks between re-acquisition searches (they are slow)
        self.ticks_since_reacquire = 0
        self.lost_ticks = 0

    def predict(self, speed: float, commanded_steer: float, dt: float) -> None:
        # The applied steering lags the command by the steering rate limit.
        step = STEER_RATE * dt
        self.steer += float(np.clip(commanded_steer - self.steer, -step, step))
        beta = math.atan(0.52 * math.tan(self.steer))
        self.x += speed * math.cos(self.yaw + beta) * dt
        self.y += speed * math.sin(self.yaw + beta) * dt
        yaw_rate = speed / WHEELBASE_M * math.tan(self.steer) * math.cos(beta) / (1 + UNDERSTEER * speed * speed)
        self.yaw += yaw_rate * dt
        noise = ODOMETRY_NOISE_PER_M * speed * dt + ODOMETRY_NOISE_PER_TICK
        noise[2] += 0.15 * abs(yaw_rate) * dt
        self.cov = self.cov + np.diag(noise**2)
        self._project()

    def _project(self) -> None:
        t = self.track
        n = len(t.s)
        window = np.arange(-30, 60)
        idx = (self.index + window) % n
        d2 = (t.cx[idx] - self.x) ** 2 + (t.cy[idx] - self.y) ** 2
        self.index = int(idx[int(np.argmin(d2))])

    def _moved(self, pose: tuple[float, float, float], delta: np.ndarray) -> tuple[float, float, float]:
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        return x + delta[0] * c - delta[1] * s, y + delta[0] * s + delta[1] * c, yaw + delta[2]

    def _match(self, runs: RoadRuns, pose: tuple[float, float, float], max_gap: float = 0.3):
        right, left = predict_edges(self.track, *pose, self.index)
        return associate(runs, right, left, self.inset, max_gap)

    def _residuals(self, edges, pose: tuple[float, float, float]) -> np.ndarray:
        right, left = predict_edges(self.track, *pose, self.index)
        return np.asarray(edges.laterals - edges.predict(right, left))

    def _reacquire(self, runs: RoadRuns, pose: tuple[float, float, float]) -> tuple[float, float, float]:
        """Search yaw and lateral offsets for the pose that explains the most road edges."""
        best, best_score = pose, -1.0
        for dyaw in np.linspace(-0.45, 0.45, 13):
            for dlat in np.linspace(-0.6, 0.6, 5):
                candidate = self._moved(pose, np.array([0.0, dlat, dyaw]))
                edges = self._match(runs, candidate, 0.15)
                if not len(edges.distances):
                    continue
                r = np.abs(self._residuals(edges, candidate))
                score = float(np.sum(r < 0.12)) - 0.5 * abs(dyaw) - 0.2 * abs(dlat)
                if score > best_score:
                    best, best_score = candidate, score
        return best if best_score >= 8 else pose

    def correct(self, frame: np.ndarray) -> None:
        runs = road_runs(frame)
        pose = (self.x, self.y, self.yaw)
        edges = self._match(runs, pose)
        self.ticks_since_reacquire += 1
        if len(edges.distances) < 8 and self.ticks_since_reacquire >= self.reacquire_every:
            self.ticks_since_reacquire = 0
            found = self._reacquire(runs, pose)
            if found != pose:
                pose = found
                self.cov = np.maximum(self.cov, np.diag([0.3, 0.15, 0.1]) ** 2)
        total = np.zeros(3)
        prior = np.linalg.inv(self.cov)
        h = prior
        for _ in range(3):
            edges = self._match(runs, pose)
            self.matched = len(edges.distances)
            if self.matched < 6:
                break
            self.inset = edges.inset
            r0 = self._residuals(edges, pose)
            columns = []
            for axis, eps in ((0, 0.05), (1, 0.05), (2, 0.01)):
                delta = np.zeros(3)
                delta[axis] = eps
                columns.append((self._residuals(edges, self._moved(pose, delta)) - r0) / eps)
            jac = np.column_stack(columns)
            valid = np.isfinite(r0) & np.all(np.isfinite(jac), axis=1)
            if valid.sum() < 6:
                break
            r, jac, d = r0[valid], jac[valid], edges.distances[valid]
            # Far rows are less precise; down-weight outliers.
            sigma = 0.04 + 0.02 * d
            weight = 1.0 / sigma**2 / (1.0 + (r / (3 * sigma)) ** 2) / CAMERA_SIGMA_SCALE**2
            h = jac.T @ (weight[:, None] * jac) + prior
            g = jac.T @ (weight * r) + prior @ total
            step = np.clip(-np.linalg.solve(h, g), -MAX_STEP - total, MAX_STEP - total)
            pose = self._moved(pose, step)
            total += step
            self.residual = float(np.sqrt(np.mean(r**2)))
            if np.all(np.abs(step) < [0.005, 0.005, 0.002]):
                break
        self.x, self.y, self.yaw = pose
        self.cov = np.linalg.inv(h)
        self.lost_ticks = self.lost_ticks + 1 if self.matched < 6 else 0
        self._project()


class RacingLineFollower:
    """Pure pursuit on a known circuit's racing line, from a tracked pose."""

    def __init__(self, track: Track, pose: PoseTracker | None = None) -> None:
        self.track = track
        self.pose = pose or PoseTracker(track)
        self.last_tick: int | None = None
        self.last_steer = 0.0
        self.use_camera = True

    def observe(self, observation: Observation) -> None:
        """Advance the pose by odometry, then correct it from the camera."""
        speed = float(observation.speed_mps)
        if self.last_tick is not None:
            dt = CONTROL_DT * min(max(1, observation.tick - self.last_tick), 20)
            self.pose.predict(speed, self.last_steer, dt)
        self.last_tick = observation.tick
        if self.use_camera:
            self.pose.correct(observation.frame)

    @property
    def healthy(self) -> bool:
        # Odometry alone holds the pose for a second or two (e.g. inside hairpins,
        # where the road leaves the view); the covariance says when it stops.
        sd = np.sqrt(np.diag(self.pose.cov))
        return self.pose.lost_ticks < 40 and sd[1] < 0.2 and sd[2] < 0.12

    def drive(self, observation: Observation) -> Action:
        self.observe(observation)
        steer, target = self.control(float(observation.speed_mps))
        self.last_steer = steer
        return Action(steer, target)

    def control(self, speed: float) -> tuple[float, float]:
        t = self.track
        p = self.pose
        n = len(t.s)
        # Nearest racing-line point, searched near the centreline index.
        window = (p.index + np.arange(-20, 40)) % n
        i = int(window[int(np.argmin((t.rx[window] - p.x) ** 2 + (t.ry[window] - p.y) ** 2))])
        lookahead = 0.55 + 0.17 * max(speed, 0.0)
        j = (i + int(round(lookahead / t.step_m))) % n
        dx, dy = t.rx[j] - p.x, t.ry[j] - p.y
        c, s = math.cos(p.yaw), math.sin(p.yaw)
        fwd, lat = c * dx + s * dy, -s * dx + c * dy
        dist2 = max(fwd * fwd + lat * lat, 1e-6)
        curvature = 2 * lat / dist2
        steer = float(np.clip(math.atan(WHEELBASE_M * curvature), -MAX_STEER_RAD, MAX_STEER_RAD))
        # Speed target a little ahead (response delay), over the span the car may
        # really be in given the along-track uncertainty: brake for the nearest corner.
        spread = min(2.0 * float(np.sqrt(p.cov[0, 0])), 6.0)
        first = int(round((max(speed, 1.0) * 0.15 - spread) / t.step_m))
        last = int(round((max(speed, 1.0) * 0.15 + spread) / t.step_m))
        span = (i + np.arange(first, last + 1)) % n
        return steer, float(np.min(t.speed[span]))
