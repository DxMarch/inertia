import math
import unittest

from inertia.racesim.expert import Expert, Noise
from inertia.racesim.track import RaceTrack


class ExpertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.track = RaceTrack.load("Spielberg")

    def test_noise_off_is_deterministic(self):
        x, y, yaw = self.track.geometry.point_at(10.0)
        a = Expert(self.track, noise=Noise.off(), seed=1).control(x, y, yaw, 3.0, 10.0)
        b = Expert(self.track, noise=Noise.off(), seed=2).control(x, y, yaw, 3.0, 10.0)
        self.assertEqual(a, b)

    def test_noise_varies_the_controls(self):
        x, y, yaw = self.track.geometry.point_at(10.0)
        expert = Expert(self.track, seed=3)
        steers = {round(expert.control(x, y, yaw, 3.0, 10.0)[0], 6) for _ in range(20)}
        self.assertGreater(len(steers), 1)
        self.assertTrue(all(math.isfinite(s) and abs(s) <= 0.42 for s in steers))


if __name__ == "__main__":
    unittest.main()
