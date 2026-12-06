import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from simulation.grand_prix.policy import Action, Observation, RaceSituation

from inertia.perception.cv_planner import Driver
from inertia.training.cv_planner_policy import POLICIES, BenchmarkDriver


class BenchmarkDriverTest(unittest.TestCase):
    def test_averages_godot_frame_and_history_before_planning(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        previous = frame.copy()
        frame[1, 1] = (16, 24, 32)
        previous[1, 0] = (40, 48, 56)
        observation = Observation(frame, 3.0, 1, "practice", previous_frame=previous)

        with patch.object(Driver, "drive", return_value=Action(0.0, 2.0)) as drive:
            BenchmarkDriver().drive(observation)

        (pooled,) = drive.call_args.args
        self.assertEqual(pooled.frame.shape, (120, 160, 3))
        self.assertEqual(pooled.previous_frame.shape, (120, 160, 3))
        np.testing.assert_array_equal(pooled.frame[0, 0], [4, 6, 8])
        np.testing.assert_array_equal(pooled.previous_frame[0, 0], [10, 12, 14])
        self.assertEqual(pooled.speed_mps, 3.0)

    def test_passes_cpu_observation_through_unchanged(self) -> None:
        observation = Observation(np.zeros((120, 160, 3), dtype=np.uint8), 3.0, 0, "practice")
        with patch.object(Driver, "drive", return_value=Action(0.0, 2.0)) as drive:
            BenchmarkDriver().drive(observation)
        self.assertIs(drive.call_args.args[0], observation)

    def test_both_loaded_presets_request_a_different_compound_until_served(self) -> None:
        for spec in POLICIES:
            with self.subTest(policy=spec.name), TemporaryDirectory() as directory:
                weights = Path(directory)
                spec.train((), weights, seed=0)
                driver = spec.driver()
                driver.load(weights)
                current = driver.choose_starting_tyre({"total_laps": 3, "pit_window_end_lap": 2})
                situation = RaceSituation(
                    1,
                    2,
                    3,
                    None,
                    2.0,
                    1.0,
                    True,
                    "not_required",
                    False,
                    False,
                    tyre_compound=current,
                    compounds_used=(current,),
                )
                frame = np.full((240, 320, 3), 90, dtype=np.uint8)
                observation = Observation(frame, 4.0, 1, "race", situation=situation)

                first = driver.drive(observation)
                self.assertTrue(first.pit_request)
                self.assertIn(first.pit_compound, {"soft", "medium", "hard"} - {current})

                pending = replace(situation, pit_requested=True, pit_compound_requested=first.pit_compound)
                held = driver.drive(replace(observation, tick=2, situation=pending))
                self.assertTrue(held.pit_request)
                self.assertEqual(held.pit_compound, first.pit_compound)

                served = replace(situation, mandatory_stop_served=True, two_compound_satisfied=True)
                self.assertFalse(driver.drive(replace(observation, tick=3, situation=served)).pit_request)
