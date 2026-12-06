import math
import unittest

import numpy as np

from inertia.training.race_harness import radar

PARAMS = {"length": 0.58, "width": 0.31}


class RadarTest(unittest.TestCase):
    def test_car_ahead_and_left_in_ego_frame(self):
        # Ego at the origin facing +y; the other car 3 m ahead and 0.5 m to the left, 1 m/s slower.
        xs, ys = np.array([0.0, -0.5]), np.array([0.0, 3.0])
        yaws = np.array([math.pi / 2, math.pi / 2])
        readings = radar(0, xs, ys, yaws, np.array([4.0, 3.0]), np.zeros(2), [0.0, 3.0], 100.0, PARAMS)
        car = readings[0]
        self.assertTrue(car.valid)
        self.assertAlmostEqual(car.longitudinal_m, 3.0)
        self.assertAlmostEqual(car.lateral_m, 0.5)
        self.assertGreater(car.closing_speed_mps, 0.9)  # we close in
        self.assertEqual(len(readings), 4)
        self.assertFalse(any(r.valid for r in readings[1:]))


if __name__ == "__main__":
    unittest.main()
