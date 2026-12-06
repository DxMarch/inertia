"""Collect supervised recovery frames from the public solo simulator."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from simulation.grand_prix.policy import Action, Observation
from simulation.grand_prix.time_trial import TimeTrialConfig, run_lap

from inertia.perception.cv_planner import Driver as Expert
from inertia.perception.cv_planner import PlannerParams
from inertia.perception.e2e_imitation import Driver


class Collector:
    def __init__(self, seed: int, student: Callable[[Observation], Action] | None = None) -> None:
        self.expert = Expert(PlannerParams())
        self.student = student
        self.rng = np.random.default_rng(seed)
        self.perturbation = 0.0
        self.frames: list[np.ndarray] = []
        self.speeds: list[float] = []
        self.actions: list[tuple[float, float]] = []

    def __call__(self, observation: Observation) -> Action:
        expert = self.expert.drive(observation)
        if observation.tick % 2 == 0:
            self.frames.append(observation.frame.copy())
            self.speeds.append(observation.speed_mps)
            self.actions.append((expert.steering_rad, expert.target_speed_mps))
        if self.student is not None:
            student = self.student(observation)
            if (
                abs(student.steering_rad - expert.steering_rad) < 0.10
                and abs(student.target_speed_mps - expert.target_speed_mps) < 1.2
                and expert.target_speed_mps > 0
            ):
                return student
            return expert

        if observation.tick % 8 == 0:
            self.perturbation = float(self.rng.uniform(-0.06, 0.06))
        steer = float(np.clip(expert.steering_rad + self.perturbation, -0.4, 0.4))
        return Action(steer, expert.target_speed_mps)

    def save(self, path: Path) -> None:
        count = len(self.frames)
        np.savez_compressed(
            path,
            frames=np.stack(self.frames),
            speeds=np.asarray(self.speeds, dtype=np.float32),
            actions=np.asarray(self.actions, dtype=np.float32),
            tyre_wear=np.full(count, np.nan, dtype=np.float32),
            opponents_ahead=np.zeros(count, dtype=np.uint8),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tracks", nargs="+")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--student-weights", type=Path)
    args = parser.parse_args()

    train_tracks = json.loads(args.manifest.read_text())["split"]["train"]["tracks"]
    tracks = args.tracks if args.tracks is not None else train_tracks
    if not set(tracks) <= set(train_tracks):
        parser.error("recovery rollouts must be on manifest training circuits")

    student = None
    if args.student_weights is not None:
        driver = Driver()
        driver.load(args.student_weights)
        student = driver.drive

    args.output.mkdir(parents=True, exist_ok=True)
    for track in tracks:
        collector = Collector(args.seed, student)
        config = TimeTrialConfig(map_name=track, seed=args.seed, camera_seed=args.seed)
        result = run_lap(collector, config, cutoff_s=150)
        mode = "student" if student is not None else "perturbed"
        collector.save(args.output / f"{track.casefold()}-{args.seed}-{mode}.npz")
        print(json.dumps({**result, "frames": len(collector.frames), "mode": mode}), flush=True)


if __name__ == "__main__":
    main()
