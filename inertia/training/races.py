"""Multi-car comparisons using the optional team race simulator."""

from collections.abc import Iterable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from statistics import mean
from threading import Lock
from types import ModuleType
from typing import Any, Literal
from unittest.mock import patch

import numpy as np
from simulation.grand_prix.circuits import EVENT_TRACKS

from inertia.training.benchmark import Evaluation, Result, render
from inertia.training.model_registry import ModelRegistry
from inertia.training.policies import PolicySpec

RACE_SEEDS = (0, 1)
CONTACT_PENALTY_S = 5.0
LIMIT_PENALTY_S = 5.0
LIMIT_PENALTY_THRESHOLD = 3
RaceLook = Literal["dataset", "server"]
RACE_LOOKS = ("dataset", "server")
DEFAULT_RACE_LOOK: RaceLook = "dataset"
_RACE_CAMERA_LOCK = Lock()


@dataclass(frozen=True)
class RaceJob:
    policy: str
    version: str
    track: str
    seed: int
    look: RaceLook = DEFAULT_RACE_LOOK


@dataclass(frozen=True)
class RaceResult:
    job: RaceJob
    position: int
    finished: bool
    retired: str | None
    disqualified: bool
    race_time_s: float | None
    adjusted_race_time_s: float | None
    laps_completed: float
    strikes: int
    track_limit_strikes: int
    wall_hits: int
    contacts: int
    penalty_s: float
    stops: int
    scores: bool
    action_p99_ms: float


def race_jobs(results: Iterable[Result], look: RaceLook = DEFAULT_RACE_LOOK) -> list[RaceJob]:
    return [
        RaceJob(row.policy, row.version, track, seed, look)
        for row in results
        for track in EVENT_TRACKS
        for seed in RACE_SEEDS
    ]


def require_race_simulator() -> ModuleType:
    try:
        return import_module("inertia.racesim.race")
    except ModuleNotFoundError as error:
        if error.name not in {"inertia.racesim", "inertia.racesim.race"}:
            raise
        raise ModuleNotFoundError(
            "multi-car benchmarking requires the simulator from PR #19 in this checkout"
        ) from error


def run_race(job: RaceJob, spec: PolicySpec, weights: Path) -> RaceResult:
    sim = require_race_simulator()
    driver = spec.driver()
    driver.load(weights)
    config = sim.RaceConfig(
        track=job.track,
        seed=job.seed,
        laps=3,
        opponents=3,
        grid_slot=3,
        difficulty="medium",
        renderer="numpy",
        pit_window=(2, 2),
        max_strikes=5,
        contact_penalty_s=CONTACT_PENALTY_S,
        track_limit_penalty_threshold=LIMIT_PENALTY_THRESHOLD,
        track_limit_penalty_s=LIMIT_PENALTY_S,
    )
    # PR #19 chooses the look internally; override it at the NumPy camera boundary.
    with _RACE_CAMERA_LOCK:
        camera = sim.RaceCamera

        def make_camera(track: Any, _look: Any, *, seed: int) -> Any:
            look = (
                sim.Look.dataset() if job.look == "dataset" else sim.Look.sample(np.random.default_rng(seed), "server")
            )
            return camera(track, look, seed=seed)

        with patch.object(sim, "RaceCamera", make_camera):
            return summarize_race(job, sim.run_race(driver, config))


def summarize_race(job: RaceJob, result: dict[str, Any]) -> RaceResult:
    track_limits = result["track_limit_strikes"]
    penalty_s = result["penalty_s"]
    # The simulator groups wall hits with contacts but charges contact time only for car-to-car contact.
    limit_penalty = LIMIT_PENALTY_S if track_limits >= LIMIT_PENALTY_THRESHOLD else 0.0
    contacts = round((penalty_s - limit_penalty) / CONTACT_PENALTY_S)
    return RaceResult(
        job=job,
        position=result["position"],
        finished=result["finished"],
        retired=result["retired"],
        disqualified=result["retired"] == "black_flag",
        race_time_s=result["race_time_s"],
        adjusted_race_time_s=result["adjusted_race_time_s"],
        laps_completed=result["laps_completed"],
        strikes=result["strikes"],
        track_limit_strikes=track_limits,
        wall_hits=result["contact_strikes"] - contacts,
        contacts=contacts,
        penalty_s=penalty_s,
        stops=result["stops"],
        scores=result["scores"],
        action_p99_ms=result["latency_ms"]["p99"],
    )


def run_registered_race(job: RaceJob, specs: dict[str, PolicySpec], models: ModelRegistry) -> RaceResult:
    return run_race(job, specs[job.policy], models.path(job.policy, job.version) / "weights")


def rank_races(offline: list[Result], races: Iterable[RaceResult], look: RaceLook = DEFAULT_RACE_LOOK) -> list[Result]:
    by_job = {race.job: race for race in races}
    ranked = []
    for row in offline:
        runs = [by_job[job] for job in race_jobs([row], look)]
        dsqs = sum(race.disqualified for race in runs)
        finishers = [race for race in runs if race.finished and not race.disqualified]
        scoring_finishes = sum(race.scores for race in finishers)
        unscored = [race for race in finishers if not race.scores]
        unscored_no_stop = sum(race.stops == 0 for race in unscored)
        # Reserve P5 for unclassified results so progress-at-retirement is not treated as a finishing position.
        position = mean(race.position if race.finished and not race.disqualified else 5 for race in runs)
        times = [race.adjusted_race_time_s for race in finishers if race.adjusted_race_time_s is not None]
        mean_time = mean(times) if times else float("inf")
        metrics: dict[str, float | int] = {
            "races": len(runs),
            "disqualifications": dsqs,
            "finishes": len(finishers),
            "scoring_finishes": scoring_finishes,
            "unscored_no_stop": unscored_no_stop,
            "unscored_after_stop": len(unscored) - unscored_no_stop,
            "mean_position": position,
            "strikes": sum(race.strikes for race in runs),
            "track_limit_strikes": sum(race.track_limit_strikes for race in runs),
            "wall_hits": sum(race.wall_hits for race in runs),
            "contacts": sum(race.contacts for race in runs),
            "penalty_s": sum(race.penalty_s for race in runs),
            "worst_race_action_p99_ms": max(race.action_p99_ms for race in runs),
        }
        if times:
            metrics["mean_adjusted_race_time_s"] = mean_time
        rank = (-scoring_finishes, dsqs, position, mean_time, row.policy, row.version)
        ranked.append((rank, Result(row.policy, row.version, Evaluation(row.evaluation.score, metrics))))
    return [row for _, row in sorted(ranked, key=lambda entry: entry[0])]


def render_races(offline: list[Result], races: Iterable[RaceResult], fmt: str, look: RaceLook) -> str:
    return render(rank_races(offline, races, look), fmt, score_label="offline_score", metadata={"race_look": look})
