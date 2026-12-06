"""Tune the speed formula with a genetic algorithm using gp-sim's solo laps."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, astuple
from pathlib import Path

import numpy as np
from simulation.grand_prix.time_trial import TimeTrialConfig, run_lap

from inertia.learned_driver import Driver, SpeedParams

_BOUNDS = np.array(((4.0, 8.0), (1.5, 6.0), (0.3, 2.0), (0.0, 0.9)))
_INITIAL = SpeedParams(6.0, 3.5, 0.8, 0.35)


def _lap(weights: Path, track: str, cutoff: float, seed: int, params: SpeedParams) -> tuple[float, dict]:
    policy = Driver(params)
    policy.load(weights)
    stats = run_lap(policy.drive, TimeTrialConfig(map_name=track, seed=seed, camera_seed=seed), cutoff_s=cutoff)
    progress = float(np.clip(stats["progress_m"] / stats["track_length_m"], 0.0, 1.0))
    score = (
        float(stats["sim_time_s"])
        if stats["valid"]
        else cutoff * (3 - progress) + 10 * int(stats["track_limit_excursions"])
    )
    return score, stats


def tune(
    weights: Path, tracks: list[str], cutoff: float, seed: int, population_size: int, generations: int, workers: int
) -> SpeedParams:
    rng = np.random.default_rng(seed)
    lows, highs = _BOUNDS.T
    population = np.vstack((astuple(_INITIAL), rng.uniform(lows, highs, size=(population_size - 1, len(lows)))))
    seen: dict[SpeedParams, tuple[int, float]] = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for generation in range(generations):
            candidates = [SpeedParams(*map(float, row)) for row in population]
            pending = {
                params: [pool.submit(_lap, weights, track, cutoff, seed, params) for track in tracks]
                for params in dict.fromkeys(candidates)
                if params not in seen
            }
            for candidate, laps in pending.items():
                results = [lap.result() for lap in laps]
                invalid_laps = sum(not stats["valid"] for _, stats in results)
                score = sum(lap_score for lap_score, _ in results) / len(results)
                seen[candidate] = (invalid_laps, score)
                by_track = dict(zip(tracks, (stats for _, stats in results), strict=True))
                print(
                    json.dumps(
                        {"params": asdict(candidate), "invalid_laps": invalid_laps, "score": score, "laps": by_track}
                    ),
                    flush=True,
                )
            elite = sorted(candidates, key=seen.__getitem__)[:2]
            parents = np.asarray([astuple(params) for params in elite])
            mutation = (highs - lows) * 0.2 / np.sqrt(generation + 1)
            next_population = [*parents]
            for _ in range(population_size - len(elite)):
                child = np.where(rng.random(len(lows)) < 0.5, parents[0], parents[1])
                next_population.append(np.clip(child + rng.normal(scale=mutation), lows, highs))
            population = np.asarray(next_population)
    return min(seen, key=seen.__getitem__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--tracks", nargs="+", required=True)
    parser.add_argument("--cutoff", type=float, default=150.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--population", type=int, default=6)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.population < 3 or min(args.generations, args.workers) < 1 or not 0 < args.cutoff < float("inf"):
        parser.error("population must be at least three; generations, workers and cutoff must be positive")
    if args.seed < 0 or len(set(args.tracks)) != len(args.tracks):
        parser.error("seed must be nonnegative and tracks must be unique")
    best = tune(args.weights_dir, args.tracks, args.cutoff, args.seed, args.population, args.generations, args.workers)
    print(json.dumps({"best": asdict(best)}))


if __name__ == "__main__":
    main()
