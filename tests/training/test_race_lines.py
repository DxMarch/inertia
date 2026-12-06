import importlib.util
import math
import unittest
from unittest.mock import patch

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires uv sync --group train")
class RaceLinesTest(unittest.TestCase):
    def test_integer_pooling_matches_original_averages(self):
        from inertia.perception.garage_policy import camera_features

        rng = np.random.default_rng(42)
        for height, width in ((120, 160), (240, 320)):
            with self.subTest(height=height):
                frame = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
                source = frame
                if height == 240:
                    source = frame.reshape(120, 2, 160, 2, 3).mean(axis=(1, 3), dtype=np.float32)
                pooled = source.reshape(30, 4, 40, 4, 3).mean(axis=(1, 3), dtype=np.float32)
                np.testing.assert_array_equal(camera_features(frame), np.rint(pooled).astype(np.uint8))

    def test_white_line_threshold_with_clipped_projection(self):
        from inertia.perception import race_lines

        count = len(race_lines._DISTANCES)
        lateral = race_lines._LATERAL
        width = len(lateral)
        row = np.full(width, 65, dtype=np.uint8)
        row[(lateral > -0.85) & (lateral < -0.75)] = 210
        row[(lateral > 1.10) & (lateral < 1.20)] = 210
        frame = np.broadcast_to(row[None, :, None], (count, width, 3))
        visible = np.broadcast_to(abs(lateral) < 2, (count, width)).copy()
        visible[0] = False
        projection = np.arange(count), np.tile(np.arange(width), (count, 1)), visible
        with patch.object(race_lines, "_ground_pixels", return_value=projection):
            distances, centres = race_lines.road_centres(frame)
        np.testing.assert_array_equal(distances, race_lines._DISTANCES[1:21])
        left, right = lateral[(row == 210) & (lateral < 0)], lateral[(row == 210) & (lateral > 0)]
        np.testing.assert_allclose(centres, (left[0] + left[-1] + right[0] + right[-1]) / 4)

    def test_plan_uses_measured_distance_if_nearest_centre_is_beyond_lookahead(self):
        from simulation.grand_prix.policy import Observation

        from inertia.perception import race_lines

        observation = Observation(np.zeros((120, 160, 3), dtype=np.uint8), 1.0, 0, "race")
        with patch.object(race_lines, "road_centres", return_value=(np.array([3.0, 4.0, 5.0]), np.ones(3))):
            action = race_lines.plan(observation)
        self.assertAlmostEqual(action.steering_rad, math.atan(0.33 * 2 / (3.0**2 + 1.0**2)))
