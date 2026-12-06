import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from simulation.grand_prix.policy import Action, Observation

from inertia.training.__main__ import main
from inertia.training.benchmark import Evaluation, Result
from inertia.training.policies import PolicySpec, train_mean
from inertia.training.solo import LapResult, lap_jobs, rank_laps, run_solo_lap


class SoloTest(unittest.TestCase):
    def test_cli_prints_leaderboard_before_saving_details_and_creates_parent(self):
        row = Result("mean", "v1", Evaluation(0.1, {}))
        output = StringIO()

        def run_lap(job, specs, models, cutoff):
            return LapResult(job, "completed", True, True, 40, 40, 0, 100, 100, 20, 0.1, 0.2, 0.3)

        with (
            TemporaryDirectory() as temp,
            patch("inertia.training.__main__.Dataset.open"),
            patch("inertia.training.__main__.rank_models", return_value=([row], [])),
            patch("inertia.training.__main__.run_registered_lap", side_effect=run_lap),
            redirect_stdout(output),
        ):
            details = Path(temp) / "data" / "laps.json"
            main(["benchmark", "--lap-details", str(details)])
            self.assertEqual(len(json.loads(details.read_text())), 4)
            self.assertIn("| 1 | mean |", output.getvalue())
            output.truncate(0)
            output.seek(0)
            with self.assertRaises(OSError):
                main(["benchmark", "--lap-details", str(details / "nested.json")])
            self.assertIn("| 1 | mean |", output.getvalue())

    def test_rank_prefers_valid_laps_then_time_and_progress_over_offline(self):
        rows = [
            Result(policy, "v1", Evaluation(score, {}))
            for policy, score in [("partial", 0.0), ("stuck", 0.01), ("slow", 0.02), ("fast", 0.03)]
        ]
        jobs = lap_jobs(rows)
        self.assertEqual({job.track for job in jobs}, {"Spielberg", "Silverstone", "Spa", "Zandvoort"})
        self.assertEqual(len(jobs), 16)
        laps = []
        for job in jobs:
            lap = LapResult(job, "completed", True, True, 40, 40, 0, 100, 100, 20, 0.1, 0.2, 0.3)
            if job.policy == "slow":
                lap = replace(lap, lap_time_s=50, sim_time_s=50)
            if job.policy in {"partial", "stuck"}:
                lap = replace(
                    lap,
                    reason="collision",
                    valid=False,
                    completed=False,
                    lap_time_s=None,
                    progress_m=50 if job.policy == "partial" else 20,
                )
            laps.append(lap)
        ranked = rank_laps(rows, reversed(laps))
        self.assertEqual([row.policy for row in ranked], ["fast", "slow", "partial", "stuck"])
        self.assertEqual(ranked[0].evaluation.metrics["total_valid_lap_time_s"], 160)
        self.assertEqual(ranked[2].evaluation.metrics["collisions"], 4)
        self.assertEqual(ranked[2].evaluation.metrics["mean_progress_pct"], 50)

    def test_solo_lap_loads_weights_and_times_official_driver(self):
        weights = Path("staged")
        obs = Observation(np.zeros((120, 160, 3), dtype=np.uint8), 0.0, 0, "practice")
        seen = []

        class Driver:
            def load(self, directory):
                seen.append(directory)

            def drive(self, observation):
                seen.append(observation)
                return Action(0, 2)

        def fake_lap(drive, config, *, cutoff_s):
            self.assertEqual((config.map_name, config.seed, cutoff_s), ("Spielberg", 0, 130))
            self.assertEqual(drive(obs), Action(0, 2))
            return {
                "reason": "track_limits",
                "valid": False,
                "laps": 1,
                "lap_time_s": 50,
                "sim_time_s": 50,
                "track_limit_excursions": 2,
                "progress_m": 98,
                "track_length_m": 100,
            }

        spec = PolicySpec("test", Driver, train_mean)
        with (
            patch("simulation.grand_prix.time_trial.run_lap", side_effect=fake_lap),
            patch("inertia.training.solo.perf_counter_ns", side_effect=[0, 2_000_000]),
        ):
            result = run_solo_lap(lap_jobs([Result("test", "v1", Evaluation(0, {}))])[0], spec, weights, 130)
        self.assertEqual(seen, [weights, obs])
        self.assertFalse(result.valid)
        self.assertTrue(result.completed)
        self.assertEqual((result.progress, result.excursions), (1.0, 2))
        self.assertEqual(
            (result.actions, result.action_p50_ms, result.action_p99_ms, result.action_max_ms), (1, 2, 2, 2)
        )
