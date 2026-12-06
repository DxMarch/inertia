import math
import unittest

from inertia.racesim.pit import lane_pose, pit_lane
from inertia.racesim.track import RaceTrack


class PitLaneTest(unittest.TestCase):
    def test_lane_never_folds_and_merges_shallowly(self):
        for name in ("Silverstone", "Spielberg", "Spa", "Zandvoort"):
            track = RaceTrack.load(name)
            lane = pit_lane(track)
            poses = [lane_pose(track, lane, 0.25 * k, 0.0) for k in range(int(lane.length_m / 0.25) + 1)]
            for (x0, y0, yaw), (x1, y1, _) in zip(poses, poses[1:], strict=False):
                # always moving forward: a lane folded inside a tight bend runs backwards there
                self.assertGreater((x1 - x0) * math.cos(yaw) + (y1 - y0) * math.sin(yaw), 0.1, name)
            for k, (_, _, yaw) in enumerate(poses):
                heading = track.geometry.point_at(lane.entry_s + 0.25 * k)[2]
                self.assertLess(abs((yaw - heading + math.pi) % (2 * math.pi) - math.pi), 0.6, name)

    def test_silverstone_lane_is_right_of_the_road_as_measured(self):
        self.assertLess(pit_lane(RaceTrack.load("Silverstone")).lateral_m, 0)


if __name__ == "__main__":
    unittest.main()
