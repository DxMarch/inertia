import math
import unittest

from inertia.racesim.expert import BOT_SKILL, Expert, Traffic, with_noise
from inertia.racesim.track import RaceTrack


class ExpertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.track = RaceTrack.load("Spielberg")

    def test_noise_off_is_deterministic(self):
        x, y, yaw = self.track.geometry.point_at(10.0)
        a = Expert(self.track, with_noise(BOT_SKILL, False), seed=1).control(x, y, yaw, 3.0, 10.0)
        b = Expert(self.track, with_noise(BOT_SKILL, False), seed=2).control(x, y, yaw, 3.0, 10.0)
        self.assertEqual(a, b)

    def test_noise_varies_the_controls(self):
        x, y, yaw = self.track.geometry.point_at(10.0)
        expert = Expert(self.track, BOT_SKILL, seed=3)
        steers = {round(expert.control(x, y, yaw, 3.0, 10.0)[0], 6) for _ in range(20)}
        self.assertGreater(len(steers), 1)
        self.assertTrue(all(math.isfinite(s) and abs(s) <= 0.42 for s in steers))

    def test_recovers_slowly_after_a_spin_and_rejoins(self):
        g = self.track.geometry
        expert = Expert(self.track, with_noise(BOT_SKILL, False))
        x, y, yaw = g.point_at(10.0, -1.2)  # off the road, facing backwards
        steer, speed = expert.control(x, y, yaw + math.pi, 0.5, 10.0, lateral=-1.2)
        self.assertTrue(expert.recovering)
        self.assertLessEqual(speed, 1.5)
        x, y, yaw = g.point_at(12.0, 0.0)
        expert.control(x, y, yaw, 1.5, 12.0, lateral=0.0)
        self.assertFalse(expert.recovering)

    def test_passes_on_the_side_with_room(self):
        g = self.track.geometry
        expert = Expert(self.track, with_noise(BOT_SKILL, False))
        right, left = g.width_at(10.0)
        car = Traffic(0.9, left - 0.2, 1.0)  # slower, hugging the left edge, just ahead of us
        x, y, yaw = g.point_at(10.0, car.lateral_m + 0.05)
        expert.control(x, y, yaw, 3.0, 10.0, traffic=[car], lateral=car.lateral_m + 0.05)
        self.assertEqual(expert.pass_dir, -1.0)

    def test_never_steers_into_a_car_alongside(self):
        g = self.track.geometry
        expert = Expert(self.track, with_noise(BOT_SKILL, False))
        x, y, yaw = g.point_at(10.0, -0.3)
        for _ in range(20):  # a car level with us, just to our left
            expert.control(x, y, yaw, 3.0, 10.0, traffic=[Traffic(0.1, 0.0, 3.0)], lateral=-0.3)
            self.assertLessEqual(expert._offset(10.0) + expert.shift, -0.45 + 1e-9)

    def test_racing_line_uses_the_track_width(self):
        expert = Expert(self.track, with_noise(BOT_SKILL, False))
        right, left = self.track.geometry.width_at(0.0)
        self.assertGreater(float(abs(expert.line).max()), 0.5 * min(right, left))
        self.assertTrue(all(abs(a) < max(right, left) for a in expert.line))


if __name__ == "__main__":
    unittest.main()
