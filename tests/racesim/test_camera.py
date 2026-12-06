import unittest

import numpy as np

from inertia.racesim.camera import CarPose, Look, RaceCamera
from inertia.racesim.track import RaceTrack


class RaceCameraTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.track = RaceTrack.load("Spielberg")
        cls.camera = RaceCamera(cls.track, Look())

    def test_frame_matches_the_race_camera(self):
        x, y, yaw = self.track.geometry.point_at(5.0)
        frame = self.camera.render(x, y, yaw)
        self.assertEqual(frame.shape, (240, 320, 3))
        self.assertEqual(frame.dtype, np.uint8)
        sky = frame[:90].mean(axis=(0, 1))
        self.assertGreater(sky[2], sky[0])  # blue sky on top
        road = frame[200:, 140:180].mean(axis=(0, 1))
        self.assertLess(np.ptp(road), 25)  # grey tarmac ahead

    def test_draws_a_car_ahead(self):
        g = self.track.geometry
        x, y, yaw = g.point_at(5.0)
        empty = self.camera.render(x, y, yaw)
        car = CarPose(*g.point_at(7.0), colour=(200, 30, 30))
        with_car = self.camera.render(x, y, yaw, [car])
        changed = np.any(empty != with_car, axis=2)
        self.assertGreater(changed.sum(), 30)
        rows = np.nonzero(changed.any(axis=1))[0]
        self.assertGreater(rows.mean(), 90)  # on the road, below the horizon


if __name__ == "__main__":
    unittest.main()
