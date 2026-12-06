"""Tune the camera-only planner on clean laps in the public CPU simulator."""

import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from simulation.grand_prix.time_trial import TimeTrialConfig, run_lap

from inertia.perception.cv_planner import Driver, PlannerParams

_TRAIN_TRACKS = ("Spielberg", "Silverstone", "Spa")
_VALIDATION_TRACKS = (*_TRAIN_TRACKS, "Zandvoort")
_TRAIN_SEED = 0
_MARGIN_SEED = 1
_VALIDATION_SEED = 2
_CUTOFF_S = 130.0
_BYTES_PER_WORKER = 2 * 1024**3
_BOUNDS = {
    "max_speed": (6.5, 8.0),
    "lateral_accel": (4.0, 7.5),
    "braking": (2.8, 5.2),
    "reaction_s": (0.12, 0.32),
    "lookahead_base": (0.8, 1.1),
    "lookahead_gain": (0.10, 0.23),
    "lookahead_min": (0.95, 1.15),
    "lookahead_max": (1.55, 2.35),
    "braking_buffer": (0.35, 0.80),
    "terminal_speed": (1.3, 2.2),
    "steer_clamp": (0.36, 0.43),
}


@dataclass(frozen=True)
class Evaluation:
    params: PlannerParams
    laps: list[dict]

    @property
    def clean_tracks(self) -> set[str]:
        return {str(lap["track"]) for lap in self.laps if lap["valid"]}

    @property
    def rank(self) -> tuple[int, float]:
        return -len(self.clean_tracks), sum(float(lap["lap_time_s"]) for lap in self.laps if lap["valid"])


def _sample(rng: random.Random, center: PlannerParams | None = None) -> PlannerParams:
    values = {}
    for name, (low, high) in _BOUNDS.items():
        value = rng.uniform(low, high) if center is None else rng.gauss(getattr(center, name), (high - low) / 6)
        values[name] = round(min(high, max(low, value)), 4)
    return PlannerParams(**values)


def _lap(job: tuple[PlannerParams, str, int]) -> dict:
    params, track, camera_seed = job
    return run_lap(Driver(params).drive, TimeTrialConfig(map_name=track, camera_seed=camera_seed), cutoff_s=_CUTOFF_S)


def _evaluate(
    pool: ProcessPoolExecutor, candidates: list[PlannerParams], tracks: tuple[str, ...], camera_seed: int
) -> list[Evaluation]:
    laps = pool.map(_lap, ((params, track, camera_seed) for params in candidates for track in tracks))
    return [Evaluation(params, [next(laps) for _ in tracks]) for params in candidates]


def _stress(params: PlannerParams) -> PlannerParams:
    return replace(params, max_speed=min(8.0, params.max_speed * 1.03), lateral_accel=params.lateral_accel * 1.05)


def _beats_reference(candidate: Evaluation, reference: Evaluation) -> bool:
    return candidate.clean_tracks >= reference.clean_tracks and candidate.rank < reference.rank


def tune(run_dir: Path, *, seed: int, workers: int, random_count: int, refine_count: int) -> None:
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    rng = random.Random(seed)
    reference = PlannerParams()
    report = {
        "seed": seed,
        "random_count": random_count,
        "refine_count": refine_count,
        "workers": workers,
        "cutoff_s": _CUTOFF_S,
        "camera_seeds": {"training": _TRAIN_SEED, "margin": _MARGIN_SEED, "validation": _VALIDATION_SEED},
    }

    def save(phase: str, **results: object) -> None:
        report.update(results, wall_time_s=round(time.monotonic() - started, 1))
        (run_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"{phase}: {report['wall_time_s']} s elapsed", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        initial = [reference, *[_sample(rng) for _ in range(random_count)]]
        explored = sorted(_evaluate(pool, initial, _TRAIN_TRACKS, _TRAIN_SEED), key=lambda result: result.rank)
        save("random search", random_search=[asdict(result) for result in explored])

        parents = explored[:3]
        refined = [_sample(rng, parents[i % len(parents)].params) for i in range(refine_count)]
        local = _evaluate(pool, refined, _TRAIN_TRACKS, _TRAIN_SEED)
        ranked = sorted(explored + local, key=lambda result: result.rank)
        save("local refinement", refinement=[asdict(result) for result in local])

        finalists = [result for result in ranked if len(result.clean_tracks) == len(_TRAIN_TRACKS)][:4]
        stress_laps = _evaluate(pool, [_stress(result.params) for result in finalists], _TRAIN_TRACKS, _MARGIN_SEED)
        # Among fast clean candidates, prefer those that stay clean with higher speed targets and a different texture.
        scored = sorted(zip(finalists, stress_laps, strict=True), key=lambda pair: (pair[1].rank[0], pair[0].rank))
        selected = scored[0][0].params if scored else reference
        save(
            "safety margin", finalists=[{"training": asdict(base), "stress": asdict(stress)} for base, stress in scored]
        )

        before, after = _evaluate(pool, [reference, selected], _VALIDATION_TRACKS, _VALIDATION_SEED)
        save(
            "validation",
            validation={"reference": asdict(before), "candidate": asdict(after)},
            adopt=_beats_reference(after, before),
        )


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _available_memory_bytes() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                _, kib, _ = line.split()
                return int(kib) * 1024
    except (OSError, ValueError):
        pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages >= 0 and page_size > 0:
            return pages * page_size
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _default_workers() -> int:
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    available = _available_memory_bytes()
    memory_workers = max(1, available // _BYTES_PER_WORKER) if available is not None else 1
    return min(cores, memory_workers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs") / f"cv-planner-{time.time_ns()}")
    parser.add_argument("--seed", type=int, default=42, help="parameter sampling seed")
    parser.add_argument(
        "--workers", type=_positive_int, default=_default_workers(), help="default: limited by CPU and RAM"
    )
    parser.add_argument("--random-count", type=_positive_int, default=16)
    parser.add_argument("--refine-count", type=_positive_int, default=8)
    args = parser.parse_args()
    tune(
        args.run_dir,
        seed=args.seed,
        workers=args.workers,
        random_count=args.random_count,
        refine_count=args.refine_count,
    )


if __name__ == "__main__":
    main()
