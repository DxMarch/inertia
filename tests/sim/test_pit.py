import unittest

import numpy as np
from simulation.grand_prix.race import TrackGeometry

from inertia.sim import circuits
from inertia.sim.pit import ENTRY_BEFORE_LINE_M, PitLane


class PitLaneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.circuit = circuits.load("spielberg")
        cls.assets = circuits.to_assets(cls.circuit)
        cls.geometry = TrackGeometry(*cls.circuit.centerline.T)
        cls.lane = PitLane.build(cls.geometry)

    def test_lane_leaves_and_rejoins_the_track_on_the_right(self):
        lane = self.lane
        right = np.array([self.geometry.width_at(float(s))[0] for s in lane.track_s])
        self.assertLess(-lane.lateral[0], right[0])  # starts on the track
        self.assertLess(-lane.lateral[-1], right[-1])
        self.assertGreater(-lane.lateral.min(), right.max() + lane.width_m / 2)  # runs beside it
        self.assertAlmostEqual(lane.entry_s_m, self.geometry.length_m - ENTRY_BEFORE_LINE_M)
        self.assertTrue(0 < lane.box_m < lane.length_m)

    def test_entry_is_detected_once_when_driving_forward(self):
        length, entry = self.geometry.length_m, self.lane.entry_s_m
        self.assertTrue(self.lane.passed_entry(entry - 0.05, entry + 0.02, length))
        self.assertFalse(self.lane.passed_entry(entry + 0.02, entry + 0.05, length))
        self.assertFalse(self.lane.passed_entry(entry + 0.02, entry - 0.05, length))  # backwards

    def test_occupancy_frees_the_lane_only_in_the_copy(self):
        track = self.assets.track
        lane_track = self.lane.occupancy(track)
        spec = track.spec
        x, y, _ = self.lane.point_at(self.lane.box_m)
        col, row = (int((v - o) / spec.resolution) for v, o in zip((x, y), spec.origin[:2], strict=True))
        self.assertEqual(track.occupancy_map[row, col], 0)
        self.assertEqual(lane_track.occupancy_map[row, col], 255)


if __name__ == "__main__":
    unittest.main()
