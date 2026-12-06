"""One solo race in Daniel's race simulator, driven by the full-information oracle or a policy, with a per-tick trace.

Runs inside the Modal container (cwd = the simulator checkout, on sys.path) via `cloud_job/fullinfo_job.py`.

Race settings for a clean pace measurement (see notes/experiments/fullinfo-vs-vision.md):
pit window out of reach (no stop), wear_scale 1, no black flag, no track-limit time penalty, no deadline.

Oracle = exact pose from the simulator (`on_tick` hands it over before every action) + a minimum-curvature
racing line (Daniel's `racing_line.track.Track`) with a grip-limited speed profile, pure pursuit steering.
"""

import math
from pathlib import Path
from typing import Any

import numpy as np

CONTROL_DT = 0.05
WHEELBASE_M = 0.33
MAX_STEER_RAD = 0.4


class Oracle:
    """Pure pursuit on the racing line from the true pose; target speed = profile ahead, scaled by sqrt(grip)."""

    def __init__(self, track_name: str, params: dict[str, float], action_cls: Any) -> None:
        from inertia.racesim.track import RaceTrack

        from racing_line_track import LineParams, Track

        self.Action = action_cls
        # grip_on_straights=True (first run): the whole target incl. the 8 m/s cap is scaled by sqrt(grip), so on hard
        # tyres (grip 0.94) the car tops out at 7.75 m/s. False: grip scales only the cornering/braking profile; the
        # line is built with a raised cap (8/sqrt(0.7)) and the 8 m/s cap is applied after the grip scaling.
        self.cap = params.get("max_speed", 8.0)
        self.grip_on_straights = params.get("grip_on_straights", True)
        line_cap = self.cap if self.grip_on_straights else self.cap / math.sqrt(0.7)
        race_track = RaceTrack.load(track_name)
        self.line = Track(track_name, np.asarray(race_track.assets.centerline_widths, float), LineParams(
            edge_margin_m=params.get("edge_margin_m", 0.36),
            lateral_accel=params["lateral_accel"],
            braking=params["braking"],
            acceleration=params.get("acceleration", 9.0),
            max_speed=line_cap,
        ))
        if "lateral_accel_fast" in params:  # fast sweepers: a lower lateral limit above knee_mps (high-speed understeer)
            self.line.speed = _profile(self.line, params, line_cap)
        self.lookahead_base = params.get("lookahead_base", 0.55)
        self.lookahead_gain = params.get("lookahead_gain", 0.17)
        self.preview_s = params.get("preview_s", 0.15)
        self.pose: tuple[float, float, float] | None = None
        self.index = 0

    def choose_starting_tyre(self, race_info):
        from inertia.strategy.tyre_strategy import choose_starting_tyre

        return choose_starting_tyre(race_info)

    def drive(self, observation):
        t, (x, y, yaw) = self.line, self.pose
        speed = float(observation.speed_mps)
        n = len(t.s)
        window = (self.index + np.arange(-20, 60)) % n
        i = int(window[int(np.argmin((t.rx[window] - x) ** 2 + (t.ry[window] - y) ** 2))])
        if (t.rx[i] - x) ** 2 + (t.ry[i] - y) ** 2 > 1.0:  # lost the window (first call): global search
            i = int(np.argmin((t.rx - x) ** 2 + (t.ry - y) ** 2))
        self.index = i
        lookahead = self.lookahead_base + self.lookahead_gain * max(speed, 0.0)
        j = (i + int(round(lookahead / t.step_m))) % n
        dx, dy = t.rx[j] - x, t.ry[j] - y
        c, s = math.cos(yaw), math.sin(yaw)
        fwd, lat = c * dx + s * dy, -s * dx + c * dy
        curvature = 2 * lat / max(fwd * fwd + lat * lat, 1e-6)
        steer = float(np.clip(math.atan(WHEELBASE_M * curvature), -MAX_STEER_RAD, MAX_STEER_RAD))
        # speed: the profile over the next preview_s (the speed controller lags), scaled for tyre grip
        ahead = int(round(max(speed, 1.0) * self.preview_s / t.step_m))
        span = (i + np.arange(0, ahead + 1)) % n
        grip = getattr(observation.situation, "grip_fraction", None) or 1.0
        target = float(np.min(t.speed[span])) * math.sqrt(min(1.0, max(0.4, grip)))
        if not self.grip_on_straights:
            target = min(self.cap, target)
        return self.Action(steer, target)


def _profile(line, params, cap) -> np.ndarray:
    """Like Track._speed_profile, but corners faster than knee_mps use lateral_accel_fast instead of lateral_accel."""
    k = np.maximum(np.abs(line.curvature), 1e-4)
    limit = np.minimum(cap, np.sqrt(params["lateral_accel"] / k))
    fast = np.sqrt(params["lateral_accel_fast"] / k)
    limit = np.minimum(limit, np.maximum(params.get("knee_mps", 7.0), fast))
    acc, brk, ds, n = params.get("acceleration", 9.0), params["braking"], line.step_m, len(limit)
    v = limit.copy()
    for _ in range(2):
        for i in range(2 * n):
            j, kk = i % n, (i - 1) % n
            v[j] = min(v[j], math.sqrt(v[kk] ** 2 + 2 * acc * ds))
        for i in range(2 * n, 0, -1):
            j, kk = i % n, (i + 1) % n
            v[j] = min(v[j], math.sqrt(v[kk] ** 2 + 2 * brk * ds))
    return v


def run(spec: dict[str, Any]) -> dict[str, Any]:
    import inertia.racesim.race as race
    from inertia.racesim.camera import RaceCamera
    from inertia.racesim.track import RaceTrack

    track_name, laps, seed = spec["track"], spec["laps"], spec["seed"]
    if spec.get("look") == "dataset":  # the garage dataset's flatter Godot look (matches the GP2 practice probe)
        from inertia.racesim.camera import Look

        class DatasetLook(Look):
            @classmethod
            def sample(cls, rng, style="server"):
                return Look.dataset()

        race.Look = DatasetLook
    if spec["mode"] == "oracle":
        RaceCamera.render = lambda self, *a, **k: np.zeros((240, 320, 3), np.uint8)  # the oracle never looks
        driver = Oracle(track_name, spec["params"], race.Action)
    else:
        from inertia.racesim.policies import load_policy

        driver = load_policy(Path(spec["policy"]), "driver:Drive", Path(spec["weights"]))

    trace: dict[str, list] = {k: [] for k in ("tick", "travelled", "station", "lateral", "off", "strikes",
                                              "walls", "speed", "target", "steer", "x", "y")}

    def on_tick(tick, car, pose):
        if isinstance(driver, Oracle):
            driver.pose = (float(pose[0]), float(pose[1]), float(pose[2]))
        trace["tick"].append(tick)
        trace["travelled"].append(round(float(car.travelled), 4))
        trace["station"].append(round(float(car.station), 3))
        trace["lateral"].append(round(float(car.lateral), 4))
        trace["off"].append(int(car.off_track))
        trace["strikes"].append(car.strikes - car.wall_strikes)
        trace["walls"].append(car.wall_strikes)
        trace["x"].append(round(float(pose[0]), 3))
        trace["y"].append(round(float(pose[1]), 3))

    frame_stats: dict[str, float] = {}

    def on_frame(tick, frame, observation, action):
        if tick == 0:  # same facts the GP2 practice probe decoded from the server camera
            f = np.asarray(frame).astype(np.int16)
            r, g, b = f[..., 0], f[..., 1], f[..., 2]
            frame_stats.update(mean=round(float(f.mean()), 2),
                               red=round(float(((r > g + 40) & (r > b + 40)).mean()), 4),
                               green=round(float(((g > r + 20) & (g > b + 20)).mean()), 4))
        trace["speed"].append(round(float(observation.speed_mps), 3))
        trace["target"].append(round(float(action.target_speed_mps), 3))
        trace["steer"].append(round(float(action.steering_rad), 4))

    config = race.RaceConfig(
        track=track_name, laps=laps, seed=seed, pit_window=(99, 99), wear_scale=1.0, max_strikes=0,
        deadline_ms=0.0, track_limit_penalty_threshold=0, renderer="numpy",
    )
    result = race.run_race(driver, config, on_frame=on_frame, on_tick=on_tick)
    rt = RaceTrack.load(track_name)
    length = rt.length_m
    result.update(_metrics(trace, length, laps, result))
    result["length_m"] = round(length, 3)
    # curvature per 1 m bin (for the corner/straight split)
    k = rt.curvature
    per_m = int(round(1.0 / 0.1))
    nbin = int(length)
    result["curvature_1m"] = [round(float(np.max(k[b * per_m:(b + 1) * per_m])), 4) for b in range(nbin)]
    result["first_frame"] = frame_stats
    result["trace"] = trace
    result["spec"] = {k: v for k, v in spec.items()}
    return result


def _metrics(trace, length: float, laps: int, result) -> dict[str, Any]:
    t = np.asarray(trace["tick"], float) * CONTROL_DT
    d = np.maximum.accumulate(np.asarray(trace["travelled"], float))  # monotone for interpolation
    v = np.asarray(trace["speed"], float)
    if result.get("finished") and result.get("race_time_s"):  # close the trace at the finish line
        t, d = np.append(t, float(result["race_time_s"])), np.append(d, max(d[-1], laps * length))
    out: dict[str, Any] = {}
    crossings = []
    for lap in range(1, laps + 1):
        target = lap * length
        if lap == laps and result.get("finished") and result.get("race_time_s"):
            crossings.append(float(result["race_time_s"]))  # the trace stops just before the line
            break
        if d[-1] < target:
            break
        crossings.append(float(np.interp(target, d, t)))
    lap_times = np.diff([0.0] + crossings).tolist()
    out["lap_times_s"] = [round(x, 3) for x in lap_times]
    out["flying_laps_s"] = out["lap_times_s"][1:]
    out["best_flying_s"] = min(out["flying_laps_s"]) if out["flying_laps_s"] else None
    out["mean_flying_s"] = round(float(np.mean(out["flying_laps_s"])), 3) if out["flying_laps_s"] else None
    out["off_track_s"] = round(float(np.sum(trace["off"])) * CONTROL_DT, 2)
    out["mean_speed_mps"] = round(float(np.mean(v)), 3)
    out["max_speed_mps"] = round(float(np.max(v)), 3)
    # time at every metre of each flying lap (for per-bin time-loss analysis)
    nbin = int(length)
    out["flying_time_at_m"] = []
    for lap in range(2, len(crossings) + 1):
        s = (lap - 1) * length + np.arange(nbin + 1)
        out["flying_time_at_m"].append([round(float(x), 3) for x in np.interp(s, d, t)])
    return out
