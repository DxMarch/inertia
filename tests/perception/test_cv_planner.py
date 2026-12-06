import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from simulation.grand_prix.policy import Observation

from inertia.perception.cv_planner import DEFAULT_PARAMS, Driver, PlannerParams, _centerline


class PlannerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.observation = Observation(np.full((120, 160, 3), 90, dtype=np.uint8), 4.0, 0, "practice")

    def test_zero_argument_driver_uses_default_params(self) -> None:
        self.assertEqual(Driver().drive(self.observation), Driver(DEFAULT_PARAMS).drive(self.observation))

    def test_custom_max_speed_limits_action(self) -> None:
        action = Driver(replace(PlannerParams(), max_speed=3.0)).drive(self.observation)
        self.assertEqual(action.target_speed_mps, 3.0)

    def test_bounded_centerline_matches_full_path_through_lookahead(self) -> None:
        frame = self.observation.frame
        distances, centers = _centerline(frame)
        self.assertGreater(len(distances), 4)
        short_distances, short_centers = _centerline(frame, max_distance=1.6)
        np.testing.assert_array_equal(short_distances, [1.0, 1.25, 1.5, 1.75])
        np.testing.assert_array_equal(short_distances, distances[:4])
        np.testing.assert_array_equal(short_centers, centers[:4])

    def test_plans_from_pooled_godot_frame(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[1, 1] = (16, 24, 32)
        with patch("inertia.perception.cv_planner._centerline", return_value=(np.array([]), np.array([]))) as center:
            Driver().drive(replace(self.observation, frame=frame))
        pooled, _ = center.call_args.args
        self.assertEqual(pooled.shape, (120, 160, 3))
        np.testing.assert_array_equal(pooled[0, 0], [4, 6, 8])

    def test_custom_steer_clamp_and_terminal_speed_limit_action(self) -> None:
        params = replace(PlannerParams(), steer_clamp=0.07, terminal_speed=1.25)
        with patch("inertia.perception.cv_planner._centerline", return_value=(np.array([1.0]), np.array([0.75]))):
            action = Driver(params).drive(self.observation)
        self.assertEqual(action.steering_rad, 0.07)
        self.assertEqual(action.target_speed_mps, 1.25)
