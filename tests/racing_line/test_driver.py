import math
import unittest

import numpy as np
from simulation.grand_prix.policy import Observation

from inertia.racing_line.driver import RacingLineDriver, match_length
from inertia.racing_line.follower import PoseTracker
from inertia.racing_line.track import load_track


class MatchLengthTest(unittest.TestCase):
    def test_close_lengths_are_ambiguous(self):
        # Spielberg (343.3 m) and Zandvoort (345.3 m) are within the tolerance of each other.
        self.assertEqual(match_length(344.0), ["Spielberg", "Zandvoort"])
        self.assertEqual(match_length(560.0), ["Spa"])

    def test_unknown_length_matches_nothing(self):
        self.assertEqual(match_length(800.0), [])


class PoseTrackerTest(unittest.TestCase):
    def test_odometry_moves_along_heading_and_grows_uncertainty(self):
        tracker = PoseTracker(load_track("Spielberg"))
        x, y, yaw = tracker.x, tracker.y, tracker.yaw
        before = tracker.cov[0, 0]
        tracker.predict(speed=2.0, commanded_steer=0.0, dt=0.5)
        self.assertAlmostEqual(tracker.x - x, math.cos(yaw), places=6)
        self.assertAlmostEqual(tracker.y - y, math.sin(yaw), places=6)
        self.assertGreater(tracker.cov[0, 0], before)


class RacingLineDriverTest(unittest.TestCase):
    def test_unknown_circuit_falls_back_to_the_planner(self):
        driver = RacingLineDriver()
        driver.set_race_info({"track_length_m": 800.0})
        frame = np.full((240, 320, 3), 90, dtype=np.uint8)
        steer, speed = driver.drive(Observation(frame, 0.0, 0, "race"))
        self.assertEqual(driver.mode, "planner")
        self.assertTrue(math.isfinite(steer))
        self.assertGreater(speed, 0.0)  # creeps on instead of parking when it sees no road


if __name__ == "__main__":
    unittest.main()
