import importlib.util
import math
import unittest
from unittest.mock import patch

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires uv sync --group train")
class RaceLinesTest(unittest.TestCase):
    def test_plan_uses_measured_distance_if_nearest_centre_is_beyond_lookahead(self):
        from simulation.grand_prix.policy import Observation

        from inertia.perception import race_lines

        observation = Observation(np.zeros((120, 160, 3), dtype=np.uint8), 1.0, 0, "race")
        with patch.object(race_lines, "road_centres", return_value=(np.array([3.0, 4.0, 5.0]), np.ones(3))):
            action = race_lines.plan(observation)
        self.assertAlmostEqual(action.steering_rad, math.atan(0.33 * 2 / (3.0**2 + 1.0**2)))
