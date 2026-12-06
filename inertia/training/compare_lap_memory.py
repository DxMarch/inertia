"""Compare learned perception with and without memory in two-lap solo runs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from simulation.grand_prix import pov
from simulation.grand_prix.circuits import EVENT_TRACKS
from simulation.grand_prix.policy import CarState, FrameHistory, Observation, RaceSituation
from simulation.grand_prix.race import TrackGeometry
from simulation.grand_prix.runoff import wheel_track_excesses
from simulation.grand_prix.time_trial import TimeTrialConfig, load_track_assets, make_env, start_pose_from_centerline

from inertia.lap_memory_driver import Driver as LapMemoryDriver
from inertia.learned_driver import Driver as LearnedDriver


@dataclass(frozen=True)
class Lap:
    time_s: float | None
    excursions: int
    contacts: int


def run_stint(track: str, policy: str, weights: Path, cutoff_s: float = 300.0) -> tuple[Lap, Lap]:
    driver = LapMemoryDriver() if policy == "lap-memory" else LearnedDriver()
    driver.load(weights)
    config = TimeTrialConfig(map_name=track)
    assets = load_track_assets(track)
    geometry = TrackGeometry(*assets.centerline_widths.T)
    length = geometry.length_m
    texture, origin = pov.build_texture(
        geometry.xs, geometry.ys, geometry.w_left, geometry.w_right, seed=config.camera_seed
    )
    camera = pov.PovCamera(
        texture, origin, width=config.image_width, height=config.image_height, supersample=config.camera_supersample
    )
    history = FrameHistory()
    interval = config.control_interval_steps()
    driver.choose_starting_tyre({"track_length_m": length, "total_laps": 2})
    env = make_env(assets, config)
    laps: list[Lap] = []
    excursions = previous_excursions = contacts = 0
    last_finish = previous_station = traveled = 0.0
    off_track = False

    def project_wheel(x: float, y: float) -> tuple[float, float]:
        projected = geometry.project(x, y)
        return projected.s_m, projected.lateral_m

    try:
        state, _ = env.reset(seed=config.seed, options={"poses": start_pose_from_centerline(assets.centerline_widths)})
        params = env.unwrapped.sim.agents[0].params
        control = np.zeros((1, 2))
        for step in range(int(cutoff_s / config.physics_timestep_s)):
            if step % interval == 0:
                x, y, yaw, speed = (
                    float(state[key][0]) for key in ("poses_x", "poses_y", "poses_theta", "linear_vels_x")
                )
                frame = camera.render(x, y, yaw)
                tick = step // interval
                # Only the lap number is exposed; position along the circuit stays in the evaluator.
                situation = RaceSituation(1, len(laps) + 1, 2, None, None, 1.0, False, "not_required", False, False)
                action = driver.drive(
                    Observation(
                        frame,
                        speed,
                        tick,
                        "practice",
                        situation=situation,
                        car_state=CarState(track_limit_strikes=excursions),
                        previous_frame=history.advance(frame, tick),
                    )
                )
                control = np.array([[action.steering_rad, min(action.target_speed_mps, 8.0)]])
            state, _, terminated, truncated, _ = env.step(control)
            x, y, yaw = (float(state[key][0]) for key in ("poses_x", "poses_y", "poses_theta"))
            station = geometry.project(x, y).s_m
            traveled += (station - previous_station + length / 2) % length - length / 2
            previous_station = station
            excess = max(wheel_track_excesses(x, y, yaw, project_wheel, geometry.width_at, params))
            outside = excess > 1e-12
            excursions += int(outside and not off_track)
            off_track = outside
            if bool(state["collisions"][0]):
                contacts += 1
                break
            if env.unwrapped.lap_counts[0] > len(laps) and traveled >= (len(laps) + 0.9) * length:
                elapsed = (step + 1) * config.physics_timestep_s
                laps.append(Lap(round(elapsed - last_finish, 3), excursions - previous_excursions, contacts))
                last_finish, previous_excursions = elapsed, excursions
                if len(laps) == 2:
                    break
            if terminated or truncated:
                break
    finally:
        env.close()
    if len(laps) < 2:
        laps.append(Lap(None, excursions - previous_excursions, contacts))
    if len(laps) < 2:
        laps.append(Lap(None, 0, 0))
    return laps[0], laps[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", required=True, type=Path)
    parser.add_argument("--tracks", nargs="+", choices=EVENT_TRACKS, default=EVENT_TRACKS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            (track, policy): pool.submit(run_stint, track, policy, args.weights_dir)
            for track in args.tracks
            for policy in ("learned-perception", "lap-memory")
        }
        for (track, policy), result in jobs.items():
            print(
                json.dumps({"track": track, "policy": policy, "laps": [asdict(lap) for lap in result.result()]}),
                flush=True,
            )


if __name__ == "__main__":
    main()
