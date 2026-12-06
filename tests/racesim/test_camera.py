import os
import shutil
import unittest

import numpy as np

from inertia.racesim.camera import CAR_COLOURS, CarPose, Look, RaceCamera
from inertia.racesim.godot_camera import GodotCamera, find_godot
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


class GodotCameraTest(unittest.TestCase):
    def test_team_livery_follows_car_when_a_render_slot_is_reused(self):
        try:
            find_godot()
        except FileNotFoundError as error:
            self.skipTest(str(error))
        if not os.environ.get("DISPLAY") and not shutil.which("xvfb-run"):
            self.skipTest("Godot needs a display or xvfb-run")

        track = RaceTrack.load("Spielberg")
        camera = GodotCamera(track)
        self.addCleanup(camera.close)
        pose = track.geometry.point_at(5.0)
        car_pose = track.geometry.point_at(6.0)
        empty = camera.render(*pose)
        red = camera.render(*pose, [CarPose(*car_pose, colour=(200, 30, 30))])
        blue = camera.render(*pose, [CarPose(*car_pose, colour=(40, 90, 210))])

        red_paint = red[:, :, 0].astype(int) - red[:, :, 2] > 40
        blue_paint = blue[:, :, 2].astype(int) - blue[:, :, 0] > 40
        self.assertGreater(np.count_nonzero(red_paint & blue_paint), 20)

        teal = camera.render(*pose, [CarPose(*car_pose, colour=CAR_COLOURS[0])]).astype(int)
        lime_trim = (teal[:, :, 1] - teal[:, :, 2] > 60) & (teal[:, :, 1] - teal[:, :, 0] < 55)
        self.assertGreater(np.count_nonzero(lime_trim & np.any(teal != empty, axis=2)), 5)
        np.testing.assert_array_equal(empty, camera.render(*pose))


if __name__ == "__main__":
    unittest.main()
