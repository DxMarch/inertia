import unittest

import numpy as np

from inertia.sim import circuits
from inertia.sim.godot import scene


class SceneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.circuit = circuits.load("zandvoort")
        cls.runoff = circuits.to_assets(cls.circuit).runoff

    def test_look_is_deterministic_in_the_seed(self):
        self.assertEqual(scene.look_from_seed(3), scene.look_from_seed(3))
        self.assertNotEqual(scene.look_from_seed(3), scene.look_from_seed(4))

    def test_road_and_lines_follow_per_point_widths(self):
        look = scene.look_from_seed(0)
        built = scene.build(self.circuit.centerline, look, "dataset")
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
        built = scene.build(self.circuit.centerline, scene.look_from_seed(0), "dataset")
        road = next(s for s in built.surfaces if s.name == "road")
        xy = self.circuit.centerline[:, :2]
        self.assertAlmostEqual(float(road.positions[:, 2].max()), float(-xy[:, 1].min()), delta=1.5)
        self.assertTrue(np.all(road.positions[:, 1] == scene.ROAD_Y))

    def test_race_style_draws_road_runoff_and_kerbs_only(self):
        built = scene.build(self.circuit.centerline, scene.look_from_seed(0), "race", self.runoff)
        names = {s.name for s in built.surfaces}
        self.assertTrue({"road", "line", "flat", "grass", "asphalt", "gravel", "start"} <= names)
        self.assertFalse(any(name.startswith("barrier-") for name in names))

    def test_payload_matches_headers(self):
        built = scene.build(self.circuit.centerline, scene.look_from_seed(0), "race", self.runoff)
        expected = sum(20 * s.header()["vertices"] for s in built.surfaces)
        self.assertEqual(len(built.payload()), expected)

    def test_race_style_needs_runoff(self):
        with self.assertRaises(ValueError):
            scene.build(self.circuit.centerline, scene.look_from_seed(0), "race")


if __name__ == "__main__":
    unittest.main()
