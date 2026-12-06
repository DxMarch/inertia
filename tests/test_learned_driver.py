import math
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from simulation.grand_prix.policy import Observation

from inertia.learned_driver import Driver, SpeedParams
from inertia.perception.learned import CHECKPOINT, model_pixels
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

    @patch("inertia.learned_driver._centerline")
    @patch("inertia.learned_driver.Perception")
    def test_edge_recovery_steers_inward_and_caps_speed(self, model, centerline):
        model.return_value.predict.return_value = (0.0, 0.0)
        driver = Driver(SpeedParams(lateral_accel_mps2=24.0))
        driver.load(Path("weights"))
        obs = Observation(np.zeros((120, 160, 3), dtype=np.uint8), 6.0, 0, "practice")
        distances = np.array([1.0, 1.25, 1.5, 1.75])
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                centerline.return_value = distances, np.full(4, 0.60 * direction)
                action = driver.drive(obs)
                expected = math.atan(0.66 * 0.60 / (1.75**2 + 0.60**2))
                self.assertAlmostEqual(action.steering_rad, expected * direction)
                self.assertEqual(action.target_speed_mps, 5.5)

        centerline.return_value = distances, np.array([0.60, 0.30, 0.0, -0.10])
        action = driver.drive(obs)
        self.assertEqual(action.steering_rad, 0.0)
        self.assertEqual(action.target_speed_mps, driver.params.max_speed_mps)

    @patch("inertia.learned_driver._centerline")
    @patch("inertia.learned_driver.Perception")
    def test_speed_respects_grip_limit_of_recovery_steering(self, model, centerline):
        model.return_value.predict.return_value = (0.0, 0.0)
        centerline.return_value = np.array([1.0, 1.25, 1.5, 1.75]), np.full(4, 0.60)
        driver = Driver()
        driver.load(Path("weights"))
        obs = race_observation(lap=1, wear=0.0, stop_served=False)

        action = driver.drive(obs)
        self.assertGreater(action.steering_rad, 0.0)
        grip = obs.situation.grip_fraction
        expected = driver.params.target_speed(action.steering_rad, 0.0, grip, obs.speed_mps)
        self.assertLess(expected, 5.5)
        self.assertAlmostEqual(action.target_speed_mps, expected)

    def test_weights_cannot_be_loaded_from_outside_staged_directory(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside.pt"
            outside.touch()
            weights = root / "weights"
            weights.mkdir()
            (weights / CHECKPOINT).symlink_to(outside)
            with self.assertRaises(FileNotFoundError):
                Driver().load(weights)

    @unittest.skipUnless(find_spec("inertia.training.policies"), "model factory not installed")
    def test_factory_plugin_registers_no_argument_driver(self):
        from inertia.training.policies import registry

        policy = registry(["inertia.training.learned_plugin"])["learned-perception"]
        self.assertIsInstance(policy.driver(), Driver)
