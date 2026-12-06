import unittest
from unittest.mock import patch

import numpy as np
from simulation.grand_prix.policy import Action, Observation

from inertia.perception.cv_planner import Driver
from inertia.training.cv_planner_policy import BenchmarkDriver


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
