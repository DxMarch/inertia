import math
import unittest

import numpy as np

from inertia.racesim.expert import BOT_SKILL, Expert, Traffic, racing_line, speed_profile, with_noise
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

    def test_bots_differ_a_little_in_pace(self):
        tops = [Expert(self.track, BOT_SKILL, seed=seed).max_speed for seed in range(8)]
        self.assertGreater(len({round(top, 3) for top in tops}), 4)
        self.assertTrue(all(abs(top / BOT_SKILL.max_speed - 1) <= 0.07 for top in tops))

    def test_recovers_slowly_after_a_spin_and_rejoins(self):
        g = self.track.geometry
        expert = Expert(self.track, with_noise(BOT_SKILL, False))
        x, y, yaw = g.point_at(10.0, -1.2)  # off the road, facing backwards
        steer, speed = expert.control(x, y, yaw + math.pi, 0.5, 10.0, lateral=-1.2)
        self.assertTrue(expert.recovering)
        self.assertLessEqual(speed, 1.5)
        line = racing_line(self.track)
        i = line.index(12.0, *g.point_at(12.0)[:2], self.track.length_m)
        expert.control(*line.xy[i], line.heading[i], 1.5, 12.0, lateral=float(line.lateral[i]))
        self.assertFalse(expert.recovering)

    def test_turning_in_hard_is_not_a_spin(self):
        g = self.track.geometry
        expert = Expert(self.track, with_noise(BOT_SKILL, False))
        x, y, yaw = g.point_at(10.0)
        _, speed = expert.control(x, y, yaw + 1.4, 3.0, 10.0)
        self.assertFalse(expert.recovering)
        self.assertGreater(speed, 1.5)

    def test_passes_on_the_side_with_room(self):
        g = self.track.geometry
        expert = Expert(self.track, with_noise(BOT_SKILL, False))
        right, left = g.width_at(10.0)
        car = Traffic(0.9, left - 0.2, 1.0)  # slower, hugging the left edge, just ahead of us
        x, y, yaw = g.point_at(10.0, car.lateral_m + 0.05)
        expert.control(x, y, yaw, 3.0, 10.0, traffic=[car], lateral=car.lateral_m + 0.05)
        self.assertEqual(expert.pass_dir, -1.0)

    def test_a_pass_stays_on_the_car_it_started_on(self):
        g = self.track.geometry
        expert = Expert(self.track, with_noise(BOT_SKILL, False))
        right, left = g.width_at(10.0)
        slow = Traffic(0.9, left - 0.2, 1.0, car=1)  # slower, hugging the left edge, just ahead of us
        beside = Traffic(-0.4, -right + 0.2, 3.0, car=2)  # nearer along the track, in the other lane
        x, y, yaw = g.point_at(10.0, slow.lateral_m + 0.05)
        expert.control(x, y, yaw, 3.0, 10.0, traffic=[slow], lateral=slow.lateral_m + 0.05)
        expert.control(x, y, yaw, 3.0, 10.0, traffic=[slow, beside], lateral=slow.lateral_m + 0.05)
        self.assertEqual((expert.pass_dir, expert.pass_car), (-1.0, 1))

    def test_follows_a_slower_car_it_cannot_pass_without_stopping(self):
        g = self.track.geometry
        expert = Expert(self.track, with_noise(BOT_SKILL, False))
        x, y, yaw = g.point_at(10.0)
        cars = [Traffic(1.5, -0.5, 2.0), Traffic(1.5, 0.0, 2.0), Traffic(1.5, 0.5, 2.0)]  # a wall of cars
        _, speed = expert.control(x, y, yaw, 4.0, 10.0, traffic=cars)
        self.assertEqual(expert.pass_dir, 0.0)
        self.assertLess(speed, 4.0)
        self.assertGreater(speed, 1.0)

    def test_never_steers_into_a_car_alongside(self):
        g = self.track.geometry
        expert = Expert(self.track, with_noise(BOT_SKILL, False))
        x, y, yaw = g.point_at(10.0, -0.3)
        line = racing_line(self.track)
        on_line = float(line.lateral[line.index(10.0, x, y, self.track.length_m)])
        for _ in range(20):  # a car level with us, just to our left
            expert.control(x, y, yaw, 3.0, 10.0, traffic=[Traffic(0.1, 0.0, 3.0)], lateral=-0.3)
            self.assertLessEqual(on_line + expert.shift, -0.3 + 1e-6)  # no road to move away, so it holds

    def test_racing_line_goes_wide_before_a_corner_and_stays_on_the_road(self):
        g, line = self.track.geometry, racing_line(self.track)
        corner = int(np.argmax(np.abs(line.curvature)))
        side = float(np.sign(line.curvature[corner]))  # + = a left-hander
        before = (corner - np.arange(40, 120)) % len(line.xy)  # 4 to 12 m before the apex
        self.assertGreater(side * float(line.lateral[corner]), 0.3)  # the apex is on the inside
        self.assertLess(float((side * line.lateral[before]).min()), -0.3)  # the entry is on the outside
        for i in range(0, len(line.xy), 10):
            right, left = g.width_at(float(line.station[i]))
            self.assertTrue(-right + 0.2 < line.lateral[i] < left - 0.2)

    def test_speed_profile_brakes_for_corners_and_never_stops(self):
        line = racing_line(self.track)
        profile = speed_profile(line.curvature, BOT_SKILL.max_speed, BOT_SKILL.lateral_accel, BOT_SKILL.braking)
        self.assertGreater(float(profile.min()), 2.0)
        self.assertLess(float(profile.min()), 0.8 * BOT_SKILL.max_speed)
        self.assertAlmostEqual(float(profile.max()), BOT_SKILL.max_speed)
        self.assertLessEqual(float(np.abs(np.diff(profile**2)).max()), 2 * BOT_SKILL.braking * 0.1 + 1e-6)


if __name__ == "__main__":
    unittest.main()
