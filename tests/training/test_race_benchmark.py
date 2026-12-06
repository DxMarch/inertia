import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from inertia.training.benchmark import Evaluation, Result
from inertia.training.model_registry import ModelRegistry
from inertia.training.race_benchmark import RaceJob, RaceResult, race_jobs, rank_races, run_registered_race
from inertia.training.simulator import SIM_COMMIT, SIM_TAG


class RaceBenchmarkTest(unittest.TestCase):
    def test_registered_race_uses_fixed_dataset_look_and_records_pin(self):
        job = RaceJob("mean", "v1", "Spielberg")
        with patch("inertia.training.race_benchmark.run_race", return_value={}) as race:
            result = run_registered_race(job, {"mean": Mock()}, ModelRegistry(Path("models")), 240.0)
        self.assertFalse(race.call_args.args[1].random_look)
        self.assertEqual(result.summary["look"], "dataset")
        self.assertEqual(result.summary["simulator_tag"], SIM_TAG)
        self.assertEqual(result.summary["simulator_commit"], SIM_COMMIT)

    def test_scoring_finishes_outrank_offline_error_and_report_penalties(self):
        rows = [Result("fast", "v1", Evaluation(0.1, {})), Result("legal", "v1", Evaluation(0.5, {}))]
        completed = dict(
            finished=True,
            scores=True,
            laps_completed=3,
            laps=3,
            stops=1,
            retired=None,
            strikes=1,
            contact_strikes=1,
            penalty_s=5,
            adjusted_race_time_s=100,
            latency_ms={"p99": 9},
        )
        disqualified = dict(
            completed,
            finished=False,
            scores=False,
            laps_completed=2,
            stops=0,
            retired="black_flag",
            strikes=5,
            adjusted_race_time_s=None,
        )
        ranked = rank_races(
            rows,
            [RaceResult(job, completed if job.policy == "legal" else disqualified) for job in race_jobs(rows)],
        )
        self.assertEqual([row.policy for row in ranked], ["legal", "fast"])
        self.assertEqual(ranked[0].evaluation.metrics["pitted_races"], 4)
        self.assertEqual(ranked[0].evaluation.metrics["total_adjusted_race_time_s"], 400)
        self.assertEqual(ranked[1].evaluation.metrics["disqualifications"], 4)
        self.assertEqual(ranked[1].evaluation.metrics["penalty_s"], 20)
        self.assertEqual(ranked[1].evaluation.metrics["contact_or_wall_strikes"], 4)
