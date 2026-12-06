import unittest

import numpy as np

from inertia.racing_line.track import KNOWN_TRACKS, load_track, track_lengths

# Half the car's width, plus the steering-axle overhang at small yaw angles.
CAR_HALF_WIDTH_M = 0.2


class TrackTest(unittest.TestCase):
    def test_racing_line_keeps_the_car_inside_the_edges(self):
        for name in KNOWN_TRACKS:
            with self.subTest(name):
                track = load_track(name)
                self.assertTrue(np.all(track.offset + CAR_HALF_WIDTH_M <= track.w_left))
                self.assertTrue(np.all(-track.offset + CAR_HALF_WIDTH_M <= track.w_right))

    def test_speed_profile_is_positive_and_capped(self):
        for name in KNOWN_TRACKS:
            with self.subTest(name):
                track = load_track(name)
                self.assertGreater(track.speed.min(), 1.0)
                self.assertLessEqual(track.speed.max(), track.params.max_speed)

    def test_lengths_match_the_public_simulator(self):
        lengths = track_lengths()
        self.assertAlmostEqual(lengths["Spielberg"], 343.3, delta=0.5)
        self.assertAlmostEqual(lengths["Spa"], 560.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()
