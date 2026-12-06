import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from inertia.training.__main__ import main
from inertia.training.benchmark import Evaluation, Result
from inertia.training.policies import PolicySpec, train_mean
from inertia.training.races import RaceResult, race_jobs, rank_races, run_race
from inertia.training.solo import LapResult


class RaceTest(unittest.TestCase):
    def test_rank_disqualifications_before_position_before_adjusted_time(self):
        rows = [Result(name, "v1", Evaluation(0.1, {})) for name in ("dsq", "slow", "fast", "lower_position", "dnf")]
        races = []
        for job in race_jobs(rows):
            result = RaceResult(job, 1, True, None, False, 99, 104, 3, 1, 0, 0, 1, 5, 1, True, 1.2)
            if job.policy in ("dnf", "dsq") and job.seed == 0:
                result = replace(result, finished=False, race_time_s=None, adjusted_race_time_s=None, scores=False)
                if job.policy == "dsq":
                    result = replace(result, retired="black_flag", disqualified=True)
            if job.policy == "lower_position":
                result = replace(result, position=2, adjusted_race_time_s=95)
            if job.policy == "slow":
                result = replace(result, adjusted_race_time_s=109)
            races.append(result)
        self.assertEqual(len(races), 40)
        self.assertEqual({race.job.seed for race in races}, {0, 1})
        ranked = rank_races(rows, reversed(races))
        self.assertEqual([row.policy for row in ranked], ["fast", "slow", "lower_position", "dnf", "dsq"])
        self.assertEqual(ranked[0].evaluation.metrics["penalty_s"], 40)
        self.assertEqual(ranked[-1].evaluation.metrics["disqualifications"], 4)

    def test_scoring_finishes_outrank_unscored_wins(self):
        rows = [Result(name, "v1", Evaluation(0.1, {})) for name in ("winner", "scorer")]
        races = []
        for job in race_jobs(rows):
            result = RaceResult(job, 1, True, None, False, 99, 99, 3, 0, 0, 0, 0, 0, 0, False, 1.2)
            if job.policy == "winner":
                result = replace(result, stops=job.seed)
            elif job.seed == 0:
                result = replace(result, position=3, race_time_s=110, adjusted_race_time_s=110, stops=1, scores=True)
            else:
                result = replace(
                    result,
                    finished=False,
                    retired="black_flag",
                    disqualified=True,
                    race_time_s=None,
                    adjusted_race_time_s=None,
                    laps_completed=1,
                )
            races.append(result)
        ranked = rank_races(rows, races)
        self.assertEqual([row.policy for row in ranked], ["scorer", "winner"])
        self.assertEqual(ranked[0].evaluation.metrics["scoring_finishes"], 4)
        self.assertEqual(ranked[0].evaluation.metrics["unscored_no_stop"], 0)
        self.assertEqual(ranked[0].evaluation.metrics["unscored_after_stop"], 0)
        self.assertEqual(ranked[1].evaluation.metrics["unscored_no_stop"], 4)
        self.assertEqual(ranked[1].evaluation.metrics["unscored_after_stop"], 4)

    def test_loaded_driver_and_official_strike_settings(self):
        driver = Mock()
        job = race_jobs([Result("test", "v1", Evaluation(0.1, {}))])[1]
        simulation = Mock(
            return_value={
                "position": 3,
                "finished": False,
                "retired": "black_flag",
                "race_time_s": None,
                "adjusted_race_time_s": None,
                "laps_completed": 1.5,
                "strikes": 5,
                "track_limit_strikes": 3,
                "contact_strikes": 2,
                "penalty_s": 10,
                "stops": 0,
                "scores": False,
                "latency_ms": {"p99": 1.2},
            }
        )
        camera, look = Mock(), Mock()
        simulator = SimpleNamespace(RaceConfig=dict, RaceCamera=camera, Look=look, run_race=simulation)

        def simulate(_driver, config):
            simulator.RaceCamera("track", "ignored", seed=config["seed"])
            return simulation.return_value

        simulation.side_effect = simulate
        weights = Path("staged")
        with patch("inertia.training.races.require_race_simulator", return_value=simulator):
            result = run_race(job, PolicySpec("test", lambda: driver, train_mean), weights)
        driver.load.assert_called_once_with(weights)
        look.dataset.assert_called_once_with()
        look.sample.assert_not_called()
        camera.assert_called_once_with("track", look.dataset.return_value, seed=1)
        self.assertIs(simulator.RaceCamera, camera)
        supplied_driver, config = simulation.call_args.args
        self.assertIs(supplied_driver, driver)
        self.assertEqual(
            config,
            dict(
                track=job.track,
                seed=1,
                laps=3,
                opponents=3,
                grid_slot=3,
                difficulty="medium",
                renderer="numpy",
                pit_window=(2, 2),
                max_strikes=5,
                contact_penalty_s=5.0,
                track_limit_penalty_threshold=3,
                track_limit_penalty_s=5.0,
            ),
        )
        self.assertTrue(result.disqualified)
        self.assertEqual(
            (result.contacts, result.wall_hits, result.track_limit_strikes, result.penalty_s), (1, 1, 3, 10)
        )
        with patch("inertia.training.races.require_race_simulator", return_value=simulator):
            run_race(replace(job, look="server"), PolicySpec("test", lambda: driver, train_mean), weights)
        self.assertEqual(look.sample.call_args.args[1], "server")
        camera.assert_called_with("track", look.sample.return_value, seed=1)

    def test_cli_preserves_solo_output_and_writes_race_outputs(self):
        row = Result("mean", "v1", Evaluation(0.1, {}))
        output = StringIO()

        def lap(job, *_):
            return LapResult(job, "completed", True, True, 40, 40, 0, 100, 100, 20, 0.1, 0.2, 0.3)

        def race(job, *_):
            return RaceResult(job, 1, True, None, False, 99, 104, 3, 1, 0, 0, 1, 5, 1, True, 1.2)

        with (
            TemporaryDirectory() as temp,
            patch("inertia.training.__main__.Dataset.open"),
            patch("inertia.training.__main__.rank_models", return_value=([row], [])),
            patch("inertia.training.__main__.require_race_simulator"),
            patch("inertia.training.__main__.run_registered_lap", side_effect=lap),
            patch("inertia.training.__main__.run_registered_race", side_effect=race),
            redirect_stdout(output),
        ):
            leaderboard, details = (Path(temp) / "data" / name for name in ("races.csv", "races.json"))
            main(
                ["benchmark", "--format", "csv", "--race-leaderboard", str(leaderboard), "--race-details", str(details)]
            )
            self.assertIn("valid_laps", output.getvalue())
            self.assertNotIn("disqualifications", output.getvalue())
            self.assertIn("disqualifications", leaderboard.read_text())
            self.assertEqual(len(json.loads(details.read_text())), 8)
            self.assertIn("race_look", leaderboard.read_text())
            self.assertEqual({entry["job"]["look"] for entry in json.loads(details.read_text())}, {"dataset"})
            main(
                [
                    "benchmark",
                    "--format",
                    "csv",
                    "--race-leaderboard",
                    str(leaderboard),
                    "--race-details",
                    str(details),
                    "--race-look",
                    "server",
                ]
            )
            self.assertIn(",server,", leaderboard.read_text())
            self.assertEqual({entry["job"]["look"] for entry in json.loads(details.read_text())}, {"server"})
