"""One benchmark race inside the Modal container (cwd = merged simulator checkout, on sys.path).

Suites (see notes/experiments/bench.md):
  pace : solo, 3 laps, no pit window, no black flag (strikes counted), no time penalty, no start lights.
         Flying laps = laps 2 and 3.
  race : 10 laps, 3 scripted bots (difficulty from the spec), we start last, pit window 2..9, mandatory stop
         + two compounds, 5-strike black flag, 3rd track-limit breach = 5 s penalty, standing start.
Modes: "policy" (a candidate driver from /cand/<hash>/{code,weights}) or "oracle" (full information, pace only).

Camera: NumPy renderer, `Look.sample(rng, style="dataset")`: the garage dataset's flat look, jittered per seed.
"""

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

CONTROL_DT = 0.05
WHEELBASE_M = 0.33
MAX_STEER_RAD = 0.4

PACE = dict(laps=3, opponents=0, grid_slot=0, pit_window=(99, 99), max_strikes=0, track_limit_penalty_threshold=0,
            start_light_count=0)
RACE = dict(laps=10, opponents=3, grid_slot=3, pit_window=(2, 9), max_strikes=5, track_limit_penalty_threshold=3,
            track_limit_penalty_s=5.0)


class Oracle:
    """Pure pursuit on a min-curvature racing line from the true pose (from fullinfo-vs-vision, la 22 / br 12 / m 0.2)."""

    def __init__(self, track_name: str, params: dict[str, float], action_cls: Any) -> None:
        from inertia.racesim.track import RaceTrack
        from racing_line_track import LineParams, Track

        self.Action = action_cls
        rt = RaceTrack.load(track_name)
        self.line = Track(track_name, np.asarray(rt.assets.centerline_widths, float), LineParams(
            edge_margin_m=params.get("edge_margin_m", 0.2), lateral_accel=params.get("lateral_accel", 22.0),
            braking=params.get("braking", 12.0), acceleration=9.0, max_speed=8.0))
        self.pose = None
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
        if (t.rx[i] - x) ** 2 + (t.ry[i] - y) ** 2 > 1.0:
            i = int(np.argmin((t.rx - x) ** 2 + (t.ry - y) ** 2))
        self.index = i
        j = (i + int(round((0.55 + 0.17 * max(speed, 0.0)) / t.step_m))) % n
        dx, dy = t.rx[j] - x, t.ry[j] - y
        c, s = math.cos(yaw), math.sin(yaw)
        fwd, lat = c * dx + s * dy, -s * dx + c * dy
        steer = float(np.clip(math.atan(WHEELBASE_M * 2 * lat / max(fwd * fwd + lat * lat, 1e-6)),
                              -MAX_STEER_RAD, MAX_STEER_RAD))
        span = (i + np.arange(0, int(round(max(speed, 1.0) * 0.15 / t.step_m)) + 1)) % n
        grip = getattr(observation.situation, "grip_fraction", None) or 1.0
        return self.Action(steer, float(np.min(t.speed[span])) * math.sqrt(min(1.0, max(0.4, grip))))


def run(spec: dict[str, Any]) -> dict[str, Any]:
    import inertia.racesim.camera as camera
    import inertia.racesim.race as race
    from inertia.racesim.track import RaceTrack

    original_sample = camera.Look.sample.__func__
    camera.Look.sample = classmethod(lambda cls, rng, style="dataset": original_sample(cls, rng, "dataset"))
    race.Look = camera.Look

    suite, track_name, seed = spec["suite"], spec["track"], spec["seed"]
    if spec["mode"] == "oracle":
        driver = Oracle(track_name, spec.get("params", {}), race.Action)

        def blind_render(self, x, y, yaw, *a, **k):  # the oracle never looks; the render call hands it the true pose
            driver.pose = (float(x), float(y), float(yaw))  # (the merged sim calls on_tick after drive())
            return np.zeros((240, 320, 3), np.uint8)

        camera.RaceCamera.render = blind_render
    else:
        from inertia.racesim.policies import load_policy

        t0 = time.time()
        driver = load_policy(Path(spec["code"]), "driver:Drive", Path(spec["weights"]))
        load_s = time.time() - t0

    params = dict(RACE if suite == "race" else PACE)  # pace and hidden: solo 3 laps
    if suite == "race":
        params["difficulty"] = spec.get("difficulty", "hard")
    if spec.get("smoke"):  # 1 lap with bots, no pit window: checks that the driver loads and races
        params.update(laps=1, pit_window=(99, 99))
    config = race.RaceConfig(track=track_name, seed=seed, wear_scale=1.0, deadline_ms=0.0, renderer="numpy", **params)

    trace_t, trace_d, trace_off = [], [], []

    def on_tick(tick, cars, poses):
        me = next(c for c in cars if c.expert is None)
        trace_t.append(tick * CONTROL_DT)
        trace_d.append(float(me.travelled))
        trace_off.append(int(me.off_track))

    started = time.time()
    result = race.run_race(driver, config, on_tick=on_tick)
    result["wall_s"] = round(time.time() - started, 1)
    if spec["mode"] != "oracle":
        result["load_s"] = round(load_s, 2)
    length = RaceTrack.load(track_name).length_m
    result["length_m"] = round(length, 3)
    result["off_track_s"] = round(sum(trace_off) * CONTROL_DT, 2)
    result["lap_times_s"] = _lap_times(trace_t, trace_d, length, config.laps, result)
    if suite != "race":
        fly = result["lap_times_s"][1:]
        result["flying_laps_s"] = fly
        result["mean_flying_s"] = round(float(np.mean(fly)), 3) if len(fly) == config.laps - 1 else None
    result["spec"] = spec
    return result


def _lap_times(ts, ds, length, laps, result) -> list[float]:
    if not ts:
        return []
    # standing start: ticks before lights out repeat t = tick*dt from the countdown; race time starts at lights out
    t = np.asarray(ts, float)
    t = t - t[0] if result.get("sim_time_s") is not None else t
    d = np.maximum.accumulate(np.asarray(ds, float))
    # use the last `len` ticks: on_tick ticks are counted from the first frame including the countdown
    offset = max(0.0, t[-1] - float(result.get("sim_time_s") or t[-1]))
    t = t - offset
    out = []
    for lap in range(1, laps + 1):
        if lap == laps and result.get("finished") and result.get("race_time_s"):
            out.append(float(result["race_time_s"]))
            break
        if d[-1] < lap * length:
            break
        out.append(float(np.interp(lap * length, d, t)))
    return [round(x, 3) for x in np.diff([0.0] + out).tolist()]


if __name__ == "__main__":
    import json

    sys.path[:0] = ["/sim", "/bench"]
    spec = json.loads(sys.argv[1])
    json.dump(run(spec), open(sys.argv[2], "w"))
