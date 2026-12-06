import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from simulation.grand_prix.policy import Observation

from inertia.learned_driver import Driver, SpeedParams
from inertia.perception.learned import model_pixels
from tests.test_driver import race_observation


class LearnedDriverTest(unittest.TestCase):
    def test_model_pixels_averages_godot_frames_and_accepts_cpu_frames(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[0:2, 0:2] = [[[252, 0, 16], [252, 4, 8]], [[248, 12, 8], [248, 0, 0]]]
        expected = np.zeros((120, 160, 3), dtype=np.uint8)
        expected[0, 0] = [250, 4, 8]
        np.testing.assert_array_equal(model_pixels(frame), expected)
        np.testing.assert_array_equal(model_pixels(expected), expected)
        np.testing.assert_array_equal(model_pixels(frame[None]), expected[None])
        self.assertEqual(model_pixels(frame[:24, :32]).shape, (120, 160, 3))

    def test_speed_formula_respects_curvature_grip_and_braking(self):
        params = SpeedParams(max_speed_mps=8.0, lateral_accel_mps2=4.0, steering_weight=1.0, brake_gain=0.5)
        self.assertEqual(params.target_speed(0.0, 0.0, 1.0, 0.0), 8.0)
        self.assertEqual(params.target_speed(0.0, 0.25, 1.0, 0.0), 4.0)
        self.assertEqual(params.target_speed(0.0, 0.25, 0.25, 0.0), 2.0)
        self.assertEqual(params.target_speed(0.0, 0.25, 1.0, 6.0), 3.0)
        self.assertLess(params.target_speed(0.3, 0.0, 1.0, 0.0), 4.0)

    @patch("inertia.learned_driver.Perception")
    def test_steers_with_model_and_retains_required_pit_strategy(self, model):
        model.return_value.predict.return_value = (0.2, 0.2)
        driver = Driver()
        driver.load(Path("weights"))
        first = driver.drive(race_observation(lap=9, wear=0.3, stop_served=False))
        self.assertEqual(first.steering_rad, 0.2)
        self.assertTrue(first.pit_request)
        self.assertIn(first.pit_compound, ("soft", "hard"))
        again = driver.drive(race_observation(lap=9, wear=0.0, stop_served=False))
        self.assertTrue(again.pit_request)
        self.assertEqual(again.pit_compound, first.pit_compound)
        served = driver.drive(race_observation(lap=9, wear=0.0, stop_served=True, compound=first.pit_compound))
        self.assertFalse(served.pit_request)

    @patch("inertia.learned_driver.Perception")
    def test_invalid_predictions_stop_the_car(self, model):
        model.return_value.predict.return_value = (float("nan"), 0.2)
        driver = Driver()
        driver.load(Path("weights"))
        obs = Observation(np.zeros((120, 160, 3), dtype=np.uint8), 2.0, 0, "practice")
        action = driver.drive(obs)
        self.assertEqual(action.steering_rad, 0.0)
        self.assertEqual(action.target_speed_mps, 0.0)
