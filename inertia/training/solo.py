"""Closed-loop comparisons using the same solo-lap engine as `gp-sim lap`."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from simulation.grand_prix.circuits import EVENT_TRACKS
from simulation.grand_prix.policy import Action, Observation

from inertia.training.benchmark import Evaluation, Result
from inertia.training.model_registry import ModelRegistry
from inertia.training.policies import PolicySpec


@dataclass(frozen=True)
class LapJob:
    policy: str
    version: str
    track: str


@dataclass(frozen=True)
class LapResult:
    job: LapJob
    reason: str
    valid: bool
    completed: bool
    lap_time_s: float | None
    sim_time_s: float
    excursions: int
    progress_m: float
    track_length_m: float
    actions: int
    action_p50_ms: float
    action_p99_ms: float
    action_max_ms: float

    @property
    def progress(self) -> float:
        return 1.0 if self.completed else max(0.0, min(1.0, self.progress_m / self.track_length_m))


def lap_jobs(results: Iterable[Result]) -> list[LapJob]:
    return [LapJob(row.policy, row.version, track) for row in results for track in EVENT_TRACKS]


def run_solo_lap(job: LapJob, spec: PolicySpec, weights: Path, cutoff_s: float) -> LapResult:
    from simulation.grand_prix.time_trial import TimeTrialConfig, run_lap

    driver = spec.driver()
    driver.load(weights)
    latencies: list[float] = []

    def drive(observation: Observation) -> Action:
        start = perf_counter_ns()
        action = driver.drive(observation)
        latencies.append((perf_counter_ns() - start) / 1_000_000)
        if not isinstance(action, Action):
            raise TypeError("drive() must return a Grand Prix Action")
        return action

    lap = run_lap(drive, TimeTrialConfig(map_name=job.track), cutoff_s=cutoff_s)
    p50, p99 = np.percentile(latencies, [50, 99]) if latencies else (0.0, 0.0)
    return LapResult(
        job=job,
        reason=lap["reason"],
        valid=lap["valid"],
        completed=bool(lap["laps"]),
        lap_time_s=lap["lap_time_s"],
        sim_time_s=lap["sim_time_s"],
        excursions=lap["track_limit_excursions"],
        progress_m=lap["progress_m"],
        track_length_m=lap["track_length_m"],
        actions=len(latencies),
        action_p50_ms=float(p50),
        action_p99_ms=float(p99),
        action_max_ms=max(latencies, default=0.0),
    )


def run_registered_lap(job: LapJob, specs: dict[str, PolicySpec], models: ModelRegistry, cutoff_s: float) -> LapResult:
    return run_solo_lap(job, specs[job.policy], models.path(job.policy, job.version) / "weights", cutoff_s)


def rank_laps(offline: list[Result], laps: Iterable[LapResult]) -> list[Result]:
    by_job = {lap.job: lap for lap in laps}
    ranked = []
    for row in offline:
        runs = [by_job[job] for job in lap_jobs([row])]
        valid = sum(lap.valid for lap in runs)
        completed = sum(lap.completed for lap in runs)
        total_time = sum(lap.lap_time_s or 0.0 for lap in runs if lap.valid)
        progress = sum(lap.progress for lap in runs) / len(runs)
        collisions = sum(lap.reason == "collision" for lap in runs)
        excursions = sum(lap.excursions for lap in runs)
        key = (
            -valid,
            total_time if valid == len(runs) else 0.0,
            -completed,
            -progress,
            collisions,
            excursions,
            row.evaluation.score,
            row.policy,
            row.version,
        )
        metrics = {
            "valid_laps": valid,
            "completed_laps": completed,
            "mean_progress_pct": progress * 100,
            "collisions": collisions,
            "excursions": excursions,
            "worst_lap_action_p99_ms": max(lap.action_p99_ms for lap in runs),
        }
        if valid == len(runs):
            metrics["total_valid_lap_time_s"] = total_time
        ranked.append((key, Result(row.policy, row.version, Evaluation(row.evaluation.score, metrics))))
    return [row for _, row in sorted(ranked, key=lambda item: item[0])]
