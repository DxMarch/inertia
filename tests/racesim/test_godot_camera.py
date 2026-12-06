import math
import unittest

from inertia.racesim.godot_camera import CHASE_BACK_M, CHASE_HEIGHT_M, camera_pose


class CameraPoseTest(unittest.TestCase):
    def test_onboard_sits_on_the_car(self):
        self.assertEqual(camera_pose(1.0, 2.0, 0.5, None, 0.0, 0.20, 8.0), (1.0, 2.0, 0.20, 0.5, 8.0))

    def test_chase_sits_behind_and_above(self):
        x, y, z, yaw, _ = camera_pose(0.0, 0.0, math.pi / 2, None, CHASE_BACK_M, CHASE_HEIGHT_M, 13.0)
        self.assertAlmostEqual(x, 0.0)
        self.assertAlmostEqual(y, -CHASE_BACK_M)
        self.assertEqual(z, CHASE_HEIGHT_M)
        self.assertEqual(yaw, math.pi / 2)

    def test_chase_heading_lags_through_a_turn(self):
        yaw = camera_pose(0.0, 0.0, math.radians(-30), 0.0, 0.87, 0.32, 13.0, follow=0.25)[3]
        self.assertAlmostEqual(math.degrees(yaw), -7.5)

    def test_lag_takes_the_short_way_round(self):
        yaw = camera_pose(0.0, 0.0, math.radians(179), math.radians(-179), 0.87, 0.32, 13.0, follow=0.5)[3]
        self.assertAlmostEqual(abs(math.remainder(yaw - math.pi, 2 * math.pi)), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
