"""Offline solo practice on bundled circuits."""

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

from inertia.racesim.base.f1tenth_gym.envs.track import Track
import gymnasium as gym
import numpy as np

from . import pov
from .circuits import TRACKS_ROOT, track_name
from inertia.contract.policy import Action, CarState, FrameHistory, Observation
from .race import TrackGeometry
from .runoff import RunoffMap, wheel_track_excesses


@dataclass(frozen=True)
class TimeTrialConfig:
    map_name: str = "Spielberg"
    seed: int = 0
    image_width: int = 160
    image_height: int = 120
    camera_supersample: int = 2
    camera_seed: int = 0
    physics_timestep_s: float = 0.01
    control_hz: float = 20.0

    def control_interval_steps(self) -> int:
        interval = 1 / (self.physics_timestep_s * self.control_hz)
        if interval < 1 or not math.isclose(interval, round(interval)):
            raise ValueError("control period must be an integer number of physics steps")
        return round(interval)


@dataclass(frozen=True)
class TrackAssets:
    track: Track
    centerline_widths: np.ndarray
    digest_sha256: str
    runoff: RunoffMap


def load_track_assets(map_name: str, map_dir: str | Path | None = None) -> TrackAssets:
    name = track_name(map_name)
    directory = TRACKS_ROOT / name
    if map_dir is not None and Path(map_dir).resolve() not in (TRACKS_ROOT, directory):
        raise ValueError(f"use the installed map directory: {TRACKS_ROOT}")
    centerline = np.loadtxt(directory / f"{name}_centerline.csv", delimiter=",")
    track = Track.from_track_name(name)
    runoff = RunoffMap(centerline, directory / f"{name}_runoff.json")
    runoff.rasterize(track)
    digest = hashlib.sha256()
    for path in sorted(directory.iterdir()):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return TrackAssets(track, centerline, digest.hexdigest(), runoff)


def start_pose_from_centerline(centerline: np.ndarray) -> np.ndarray:
    x, y = centerline[0, :2]
    dx, dy = centerline[1, :2] - centerline[0, :2]
    return np.array([[x, y, math.atan2(dy, dx)]])


def make_env(assets: TrackAssets, config: TimeTrialConfig):
    env = gym.make(
        "inertia.racesim.base.f1tenth_gym:f1tenth-v0",
        config={
            "map": assets.track,
            "seed": config.seed,
            "num_agents": 1,
            "timestep": config.physics_timestep_s,
            "model": "st",
            "integrator": "rk4",
            "control_input": ["speed", "steering_angle"],
            "observation_config": {"type": "original"},
        },
    )
    assets.runoff.install(env)
    return env


def _load_pov_camera_module():
    return pov


def coerce_action(raw) -> Action:
    if hasattr(raw, "steering_rad") and hasattr(raw, "target_speed_mps"):
        return Action(raw.steering_rad, raw.target_speed_mps)
    steering, speed = raw
    return Action(float(steering), float(speed))


def run_lap(driver, config: TimeTrialConfig, *, cutoff_s: float) -> dict:
    assets = load_track_assets(config.map_name)
    geometry = TrackGeometry(*assets.centerline_widths.T)
    texture, origin = pov.build_texture(
        geometry.xs, geometry.ys, geometry.w_left, geometry.w_right, seed=config.camera_seed,
    )
    camera = pov.PovCamera(texture, origin, width=config.image_width, height=config.image_height,
                           supersample=config.camera_supersample)
    history = FrameHistory()
    interval = config.control_interval_steps()
    steps = math.floor(cutoff_s / config.physics_timestep_s)
    env = make_env(assets, config)
    laps = 0
    reason = "cutoff"
    excursions = 0
    off_track = False
    traveled = 0.0
    previous_station = 0.0
    elapsed = 0.0
    try:
        state, _ = env.reset(seed=config.seed, options={"poses": start_pose_from_centerline(assets.centerline_widths)})
        params = env.unwrapped.sim.agents[0].params

        def project_wheel(x, y):
            projection = geometry.project(x, y)
            return projection.s_m, projection.lateral_m

        for step in range(steps):
            x, y, yaw, speed = (float(state[key][0]) for key in
                                ("poses_x", "poses_y", "poses_theta", "linear_vels_x"))
            if step % interval == 0:
                tick = step // interval
                frame = camera.render(x, y, yaw)
                observation = Observation(frame, speed, tick, "practice",
                                          car_state=CarState(track_limit_strikes=excursions),
                                          previous_frame=history.advance(frame, tick))
                raw = driver(observation)
                try:
                    action = coerce_action(raw)
                except (TypeError, ValueError, OverflowError):
                    reason = "invalid_action"
                    break
                control = np.array([[action.steering_rad, min(action.target_speed_mps, 8.0)]])
            state, _, terminated, truncated, _ = env.step(control)
            elapsed = (step + 1) * config.physics_timestep_s
            if bool(state["collisions"][0]):
                reason = "collision"
                break

            x, y, yaw = (float(state[key][0]) for key in ("poses_x", "poses_y", "poses_theta"))
            station = geometry.project(x, y).s_m
            length = geometry.length_m
            traveled += (station - previous_station + length / 2) % length - length / 2
            previous_station = station
            excess = max(wheel_track_excesses(x, y, yaw, project_wheel, geometry.width_at, params))
            outside = excess > 1e-12
            if outside and not off_track:
                excursions += 1
            off_track = outside
            if env.unwrapped.lap_counts[0] > 0 and traveled >= 0.9 * length:
                laps = 1
                reason = "track_limits" if excursions else "completed"
                break
            if terminated or truncated:
                reason = "stopped"
                break
    finally:
        env.close()

    valid = reason == "completed"
    return {
        "track": config.map_name, "valid": valid, "reason": reason, "laps": laps,
        "lap_time_s": round(elapsed, 3) if laps else None,
        "sim_time_s": round(elapsed, 3), "track_limit_excursions": excursions,
        "progress_m": round(traveled, 3), "track_length_m": round(geometry.length_m, 3),
    }
