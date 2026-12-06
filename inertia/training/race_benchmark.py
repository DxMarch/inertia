"""Compare registered policies against the same three simulator opponents."""

from dataclasses import dataclass
from typing import Any

from simulation.grand_prix.circuits import EVENT_TRACKS
from simulation.grand_prix.policy import Action, Observation

from inertia.driver import Driver as RaceDriver
from inertia.racesim.race import RaceConfig, run_race
from inertia.training.benchmark import Evaluation, Result
from inertia.training.model_registry import ModelRegistry
from inertia.training.policies import Driver, PolicySpec
from inertia.training.simulator import simulator_metadata, verify_simulator


@dataclass(frozen=True)
class RaceJob:
    policy: str
    version: str
    track: str


@dataclass(frozen=True)
class RaceResult:
    job: RaceJob
    summary: dict[str, Any]


class PitWrapper(RaceDriver):
    def __init__(self, driver: Driver) -> None:
        super().__init__()
        self.driver = driver

    def drive(self, observation: Observation) -> Action:
        action = self.driver.drive(observation)
        pit, compound = self._pit(observation)
        if action.pit_request:
            return action
        return Action(action.steering_rad, action.target_speed_mps, pit, compound)


def race_jobs(rows: list[Result]) -> list[RaceJob]:
    return [RaceJob(row.policy, row.version, track) for row in rows for track in EVENT_TRACKS]


def run_registered_race(
    job: RaceJob, specs: dict[str, PolicySpec], models: ModelRegistry, cutoff_s: float
) -> RaceResult:
    verify_simulator()
    driver = specs[job.policy].driver()
    driver.load(models.path(job.policy, job.version) / "weights")
    if not callable(getattr(driver, "choose_starting_tyre", None)):
        driver = PitWrapper(driver)
    config = RaceConfig(
        track=job.track,
        laps=3,
        pit_window=(2, 2),
        opponents=3,
        grid_slot=3,
        difficulty="medium",
        max_strikes=5,
        renderer="numpy",
        random_look=False,
        cutoff_s=cutoff_s,
    )
    return RaceResult(job, {**run_race(driver, config), "look": "dataset", **simulator_metadata()})


def rank_races(offline: list[Result], races: list[RaceResult]) -> list[Result]:
    by_job = {race.job: race.summary for race in races}
    ranked = []
    for row in offline:
        runs = [by_job[job] for job in race_jobs([row])]
        scored = sum(summary["scores"] for summary in runs)
        finished = sum(summary["finished"] for summary in runs)
        time = sum(summary["adjusted_race_time_s"] for summary in runs if summary["scores"])
        progress = 100 * sum(summary["laps_completed"] / summary["laps"] for summary in runs) / len(runs)
        dq = sum(summary["retired"] == "black_flag" for summary in runs)
        strikes = sum(summary["strikes"] for summary in runs)
        metrics = {
            "scoring_races": scored,
            "finished_races": finished,
            "mean_progress_pct": progress,
            "pitted_races": sum(summary["stops"] > 0 for summary in runs),
            "disqualifications": dq,
            "strikes": strikes,
            "contact_or_wall_strikes": sum(summary["contact_strikes"] for summary in runs),
            "penalty_s": sum(summary["penalty_s"] for summary in runs),
            "worst_race_action_p99_ms": max(summary["latency_ms"]["p99"] for summary in runs),
        }
        if scored == len(runs):
            metrics["total_adjusted_race_time_s"] = time
        key = (-scored, time if scored == len(runs) else 0.0, -finished, -progress, dq, strikes, row.evaluation.score)
        ranked.append((key, Result(row.policy, row.version, Evaluation(row.evaluation.score, metrics))))
    return [row for _, row in sorted(ranked, key=lambda item: item[0])]
