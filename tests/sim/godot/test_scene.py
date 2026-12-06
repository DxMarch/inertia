import unittest

import numpy as np
from simulation.grand_prix.race import TrackGeometry

from inertia.sim import circuits
from inertia.sim.godot import scene
from inertia.sim.pit import PitLane


class SceneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.circuit = circuits.load("zandvoort")

    def test_look_is_deterministic_in_the_seed(self):
        self.assertEqual(scene.look_from_seed(3), scene.look_from_seed(3))
        self.assertNotEqual(scene.look_from_seed(3), scene.look_from_seed(4))

    def test_road_and_lines_follow_per_point_widths(self):
        look = scene.look_from_seed(0)
        built = scene.build(self.circuit.centerline, look)
        surfaces = {s.name: s for s in built.surfaces}
        self.assertEqual(set(surfaces), {"ground", "road", "line", "verge"})
        # The outer edge of the lines is the track edge: v (lateral offset) reaches ±width.
        v = surfaces["line"].uv[:, 1]
        right, left = self.circuit.centerline[:, 2], self.circuit.centerline[:, 3]
        self.assertAlmostEqual(float(v.max()), float(left.max()), places=4)
        self.assertAlmostEqual(float(v.min()), float(-right.max()), places=4)
        road = surfaces["road"].uv[:, 1]
        self.assertAlmostEqual(float(road.max()), float(left.max() - look.line_m), places=4)

    def test_godot_coordinates_flip_y(self):
        built = scene.build(self.circuit.centerline, scene.look_from_seed(0))
        road = next(s for s in built.surfaces if s.name == "road")
        xy = self.circuit.centerline[:, :2]
        self.assertAlmostEqual(float(road.positions[:, 2].max()), float(-xy[:, 1].min()), delta=1.5)
        self.assertTrue(np.all(road.positions[:, 1] == scene.ROAD_Y))

    def test_pit_lane_adds_only_the_lane(self):
        lane = PitLane.build(TrackGeometry(*self.circuit.centerline.T))
        built = scene.build(self.circuit.centerline, scene.look_from_seed(0), pit_lane=lane)
        names = {s.name for s in built.surfaces}
        self.assertEqual(names, {"ground", "road", "line", "verge", "pit-lane", "pit-line"})

    def test_payload_matches_headers(self):
        lane = PitLane.build(TrackGeometry(*self.circuit.centerline.T))
        built = scene.build(self.circuit.centerline, scene.look_from_seed(0), pit_lane=lane)
        expected = sum(20 * s.header()["vertices"] for s in built.surfaces)
        self.assertEqual(len(built.payload()), expected)


if __name__ == "__main__":
    unittest.main()
