import os
import shutil
import sys
import unittest
from types import SimpleNamespace

import numpy as np
from simulation.grand_prix.race import TrackGeometry

from inertia.sim import circuits
from inertia.sim.godot import binary
from inertia.sim.godot.camera import CameraSpec, GodotCamera, GodotRaceCamera, open_camera


def _godot_available() -> bool:
    try:
        binary.find()
    except FileNotFoundError:
        return False
    # macOS and a desktop session have a display; Linux CI runs Godot under xvfb-run.
    return sys.platform == "darwin" or bool(os.environ.get("DISPLAY")) or shutil.which("xvfb-run") is not None


@unittest.skipUnless(_godot_available(), "needs Godot (python -m inertia.sim godot-install) and xvfb")
class GodotCameraTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.circuit = circuits.load("zandvoort")
        cls.runoff = circuits.to_assets(cls.circuit).runoff
        cls.geometry = TrackGeometry(*cls.circuit.centerline.T)

    def test_time_trial_frames_are_deterministic_in_the_camera_seed(self):
        config = SimpleNamespace(camera_seed=4, image_width=320, image_height=240, camera_supersample=2)
        pose = self.geometry.point_at(30.0)
        with open_camera(self.circuit.centerline, config) as camera:
            first = camera.render(*pose)
            again = camera.render(*pose)
        self.assertEqual(first.shape, (240, 320, 3))
        self.assertEqual(first.dtype, np.uint8)
        np.testing.assert_array_equal(first, again)
        with open_camera(self.circuit.centerline, SimpleNamespace(camera_seed=5)) as camera:
            self.assertFalse(np.array_equal(first, camera.render(*pose)))

    def test_road_fills_the_bottom_centre_and_sky_the_top(self):
        spec = CameraSpec(supersample=1)
        with GodotCamera(self.circuit.centerline, camera_seed=1, style="dataset", spec=spec) as camera:
            frame = camera.render(*self.geometry.point_at(30.0)).astype(int)
        look = camera.look
        np.testing.assert_allclose(frame[230, 150:170].mean(0), look.tarmac, atol=20)
        self.assertGreater(frame[5, 160, 2], frame[5, 160, 0])  # blue sky

    def test_race_camera_draws_the_car_ahead_but_not_its_own(self):
        x0, y0, yaw0 = self.geometry.point_at(30.0)
        x1, y1, yaw1 = self.geometry.point_at(31.0)
        snapshot = SimpleNamespace(x=np.array([x0, x1]), y=np.array([y0, y1]), yaw=np.array([yaw0, yaw1]))
        config = SimpleNamespace(camera_width=320, camera_height=240, seed=2, include_opponents_in_camera=True)
        camera = GodotRaceCamera(self.circuit.centerline, config, [(220, 45, 45), (40, 120, 230)], runoff=self.runoff)
        try:
            behind = camera.render(snapshot, 0)
            alone = camera.camera.render(x0, y0, yaw0)
        finally:
            camera.close()
        # Car 1's blue body shows up ahead of car 0.
        blue = (behind[..., 2].astype(int) - behind[..., 0]) > 120
        self.assertGreater(int(blue.sum()), 50)
        self.assertFalse(np.array_equal(behind, alone))


if __name__ == "__main__":
    unittest.main()
