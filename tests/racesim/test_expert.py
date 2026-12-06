import math
import unittest

from inertia.racesim.expert import DIFFICULTIES, Expert, with_noise
from inertia.racesim.track import RaceTrack


class ExpertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.track = RaceTrack.load("Spielberg")

    def test_noise_off_is_deterministic(self):
        x, y, yaw = self.track.geometry.point_at(10.0)
        a = Expert(self.track, with_noise(DIFFICULTIES["medium"], False), seed=1).control(x, y, yaw, 3.0, 10.0)
        b = Expert(self.track, with_noise(DIFFICULTIES["medium"], False), seed=2).control(x, y, yaw, 3.0, 10.0)
        self.assertEqual(a, b)

    def test_noise_varies_the_controls(self):
        x, y, yaw = self.track.geometry.point_at(10.0)
        expert = Expert(self.track, DIFFICULTIES["medium"], seed=3)
        steers = {round(expert.control(x, y, yaw, 3.0, 10.0)[0], 6) for _ in range(20)}
        self.assertGreater(len(steers), 1)
        self.assertTrue(all(math.isfinite(s) and abs(s) <= 0.42 for s in steers))

    def test_racing_line_uses_the_track_width(self):
        expert = Expert(self.track, with_noise(DIFFICULTIES["hard"], False))
        right, left = self.track.geometry.width_at(0.0)
        self.assertGreater(float(abs(expert.line).max()), 0.5 * min(right, left))
        self.assertTrue(all(abs(a) < max(right, left) for a in expert.line))


if __name__ == "__main__":
    unittest.main()
