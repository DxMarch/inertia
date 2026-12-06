# Adapted from the organizers' public simulator:
# https://github.com/Zakee47/cognition-grand-prix-sim/blob/e91c1b4f0de0121402864c60c7b5cb87870888aa/src/simulation/grand_prix/time_trial.py

"""Solo laps on any circuit and palette, with timing, traces and teacher labels.

Same physics, runoff and lap rules as the public simulator's `time_trial.run_lap`,
plus: the race server's Godot camera, procedural circuits, palettes, the race's 320×240 frame size, start-pose
offsets, per-call driver latency, an optional per-tick trace, and an optional
teacher whose actions are recorded as labels (or who drives, for data generation).
"""

import math
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from simulation.grand_prix.policy import Action, CarState, FrameHistory, Observation
from simulation.grand_prix.race import TrackGeometry
from simulation.grand_prix.runoff import wheel_track_excesses
from simulation.grand_prix.time_trial import TimeTrialConfig, coerce_action, make_env

from inertia.sim import circuits, render
from inertia.sim.expert import Expert

Policy = Callable[[Observation], Any]


@dataclass(frozen=True)
class LapConfig:
    track: str = "spielberg"  # bundled name or random:<seed>
    palette: str = "local"  # see render.PALETTES, or random; CPU camera only
    camera: str = "godot"  # godot (the race server's, inertia.sim.godot) or cpu (fast fallback, render.py)
    style: str = "race"  # Godot only: race (kerbs, runoff, scenery) or dataset (the garage dataset's look)
    width: int = 160
    height: int = 120
    seed: int = 0
    cutoff_s: float = 240.0
    start_s_m: float = 0.0  # start this far along the lap
    start_lateral_m: float = 0.0  # left positive
    start_yaw_rad: float = 0.0  # relative to the centreline
    runoff: bool | None = None  # paint runoff surfaces; None keeps the palette's choice
    record: bool = False  # keep a per-tick trace
    record_frames: bool = False  # keep frames in the trace too
    teacher_drives: bool = False  # the expert drives; the policy (if any) is only observed
    steer_noise_rad: float = 0.0  # noise on the executed steering, to visit off-line poses


@dataclass
class LapResult:
    summary: dict[str, Any]
    trace: dict[str, np.ndarray] = field(default_factory=dict)


def run_lap(policy: Policy | None, config: LapConfig) -> LapResult:
    circuit = circuits.load(config.track)
    assets = circuits.to_assets(circuit)
    geometry = TrackGeometry(*assets.centerline_widths.T)
    # Seed random palettes by circuit too, so a benchmark doesn't paint every circuit alike.
    look = render.palette(config.palette, config.seed * 1_000_003 + zlib.crc32(config.track.encode()))
    if config.runoff is not None:
        look = render.replace(look, runoff=config.runoff)
    camera: Any
    if config.camera == "godot":
        from inertia.sim.godot.camera import CameraSpec, GodotCamera

        camera = GodotCamera(
            circuit.centerline,
            camera_seed=config.seed,
            style=config.style,
            runoff=assets.runoff,
            spec=CameraSpec(width=config.width, height=config.height),
        )
    elif config.camera == "cpu":
        texture, origin = render.TextureBuilder(circuit.centerline, assets.runoff).paint(look, config.seed)
        camera = render.camera(texture, origin, look, config.width, config.height)
    else:
        raise ValueError("camera must be cpu or godot")
    expert = Expert(circuit.centerline)
    if policy is None and not config.teacher_drives:
        raise ValueError("give a policy or set teacher_drives")

    sim_config = TimeTrialConfig(seed=config.seed)
    interval = sim_config.control_interval_steps()
    dt = sim_config.physics_timestep_s
    steps = math.floor(config.cutoff_s / dt)
    rng = np.random.default_rng([config.seed, 0x1A9])
    x0, y0, yaw0 = geometry.point_at(config.start_s_m, config.start_lateral_m)
    pose = np.array([[x0, y0, yaw0 + config.start_yaw_rad]])

    history = FrameHistory()
    trace: dict[str, list[Any]] = {}
    latencies: list[float] = []
    laps, reason, excursions, off_track = 0, "cutoff", 0, False
    traveled, elapsed, worst_excess = 0.0, 0.0, 0.0
    previous_station = geometry.project(x0, y0).s_m
    env = make_env(assets, sim_config)
    try:
        state, _ = env.reset(seed=config.seed, options={"poses": pose})
        params = env.unwrapped.sim.agents[0].params

        def project_wheel(x: float, y: float) -> tuple[float, float]:
            projection = geometry.project(x, y)
            return projection.s_m, projection.lateral_m

        control = np.zeros((1, 2))
        for step in range(steps):
            x, y, yaw, speed = (float(state[key][0]) for key in ("poses_x", "poses_y", "poses_theta", "linear_vels_x"))
            if step % interval == 0:
                tick = step // interval
                frame = camera.render(x, y, yaw)
                observation = Observation(
                    frame,
                    speed,
                    tick,
                    "practice",
                    car_state=CarState(track_limit_strikes=excursions),
                    previous_frame=history.advance(frame, tick),
                )
                action: Action | None = None
                if policy is not None:
                    started = time.perf_counter()
                    raw = policy(observation)
                    latencies.append((time.perf_counter() - started) * 1000)
                    try:
                        action = coerce_action(raw)
                    except (TypeError, ValueError, OverflowError):
                        reason = "invalid_action"
                        break
                teacher_steer, teacher_speed = expert(x, y, yaw, speed)
                if config.teacher_drives or action is None:
                    steer, target = teacher_steer, teacher_speed
                else:
                    steer, target = action.steering_rad, action.target_speed_mps
                steer += float(rng.normal(0, config.steer_noise_rad)) if config.steer_noise_rad else 0.0
                control = np.array([[steer, min(target, 8.0)]])
                if config.record:
                    projection = geometry.project(x, y)
                    row = {
                        "tick": tick,
                        "x": x,
                        "y": y,
                        "yaw": yaw,
                        "speed": speed,
                        "s": projection.s_m,
                        "lateral": projection.lateral_m,
                        "curvature": expert.curvature_at(projection.s_m),
                        "steer": steer,
                        "target_speed": target,
                        "teacher_steer": teacher_steer,
                        "teacher_speed": teacher_speed,
                    }
                    if config.record_frames:
                        row["frame"] = frame
                    for key, value in row.items():
                        trace.setdefault(key, []).append(value)
            state, _, terminated, truncated, _ = env.step(control)
            elapsed = (step + 1) * dt
            if bool(state["collisions"][0]):
                reason = "collision"
                break

            x, y, yaw = (float(state[key][0]) for key in ("poses_x", "poses_y", "poses_theta"))
            station = geometry.project(x, y).s_m
            length = geometry.length_m
            traveled += (station - previous_station + length / 2) % length - length / 2
            previous_station = station
            excess = max(wheel_track_excesses(x, y, yaw, project_wheel, geometry.width_at, params))
            worst_excess = max(worst_excess, excess)
            outside = excess > 1e-12
            if outside and not off_track:
                excursions += 1
            off_track = outside
            # The gym's own lap counter assumes the lap starts at the start line; count distance instead.
            if traveled >= length:
                laps = 1
                reason = "track_limits" if excursions else "completed"
                break
            if terminated or truncated:
                reason = "stopped"
                break
    finally:
        env.close()
        if hasattr(camera, "close"):
            camera.close()

    summary: dict[str, Any] = {
        "track": circuit.name,
        **({"camera": "godot", "style": config.style} if config.camera == "godot" else {"palette": look.name}),
        "size": f"{config.width}x{config.height}",
        "seed": config.seed,
        "valid": reason == "completed",
        "reason": reason,
        "lap_time_s": round(elapsed, 3) if laps else None,
        "sim_time_s": round(elapsed, 3),
        "track_limit_excursions": excursions,
        "worst_excess_m": round(worst_excess, 3),
        "progress_m": round(traveled, 3),
        "track_length_m": round(geometry.length_m, 3),
        "mean_speed_mps": round(traveled / elapsed, 3) if elapsed else 0.0,
    }
    if latencies:
        ms = np.asarray(latencies)
        summary["drive_ms"] = {
            "p50": round(float(np.percentile(ms, 50)), 2),
            "p99": round(float(np.percentile(ms, 99)), 2),
            "max": round(float(ms.max()), 2),
        }
    arrays = {key: np.asarray(values) for key, values in trace.items()}
    return LapResult(summary, arrays)
