import unittest

import numpy as np

from inertia.racesim import race
from inertia.racesim.camera import Look
from inertia.training.benchmark import Evaluation, Result
from inertia.training.race_benchmark import RaceResult, race_jobs, rank_races
from inertia.training.race_look import dataset_look


class RaceBenchmarkTest(unittest.TestCase):
    def test_dataset_look_uses_garage_preset_without_changing_opponent_seed(self):
        rng = np.random.default_rng(7)
        control = np.random.default_rng(7)
        with dataset_look():
            self.assertEqual(race.Look.sample(rng), Look.dataset())
        Look.sample(control)
        self.assertEqual(rng.random(), control.random())
        self.assertIs(race.Look, Look)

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
