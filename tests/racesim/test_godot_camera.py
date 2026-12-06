import math
import unittest

from inertia.racesim.godot_camera import CHASE_BACK_M, CHASE_HEIGHT_M, _Mesh, camera_pose


class CameraPoseTest(unittest.TestCase):
    def test_onboard_sits_on_the_car(self):
        self.assertEqual(camera_pose(1.0, 2.0, 0.5, None, 0.0, 0.20, 8.0), (1.0, 2.0, 0.20, 0.5, 8.0))

    def test_chase_sits_behind_and_above(self):
        x, y, z, yaw, _ = camera_pose(0.0, 0.0, math.pi / 2, None, CHASE_BACK_M, CHASE_HEIGHT_M, 13.0)
        self.assertAlmostEqual(x, 0.0)
        self.assertAlmostEqual(y, -CHASE_BACK_M)
        self.assertEqual(z, CHASE_HEIGHT_M)
        self.assertEqual(yaw, math.pi / 2)

    def test_chase_heading_lags_through_a_turn(self):
        yaw = camera_pose(0.0, 0.0, math.radians(-30), 0.0, 0.87, 0.32, 13.0, follow=0.25)[3]
        self.assertAlmostEqual(math.degrees(yaw), -7.5)

    def test_lag_takes_the_short_way_round(self):
        yaw = camera_pose(0.0, 0.0, math.radians(179), math.radians(-179), 0.87, 0.32, 13.0, follow=0.5)[3]
        self.assertAlmostEqual(abs(math.remainder(yaw - math.pi, 2 * math.pi)), 0.0, places=6)


class MeshTest(unittest.TestCase):
    def _areas(self, mesh):
        v = mesh.vertices
        tris = [v[i : i + 9] for i in range(0, len(v), 9)]
        return [
            (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            for a, b, c in ((t[0:3], t[3:6], t[6:9]) for t in tris)
        ]

    def test_quads_face_up_whichever_way_they_are_given(self):
        mesh = _Mesh()
        mesh.quad((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (100, 100, 100))
        mesh.quad((0, 1, 0), (1, 1, 0), (1, 0, 0), (0, 0, 0), (100, 100, 100))
        self.assertTrue(all(a < 0 for a in self._areas(mesh)))

    def test_folded_inner_edge_is_pinned_to_a_point(self):
        # the inner edge runs backwards (inside of a bend tighter than the offset): no flipped faces
        mesh = _Mesh()
        mesh.quad((1, 0, 0), (0.8, 0, 0), (2, 2, 0), (0, 2, 0), (100, 100, 100))
        areas = self._areas(mesh)
        self.assertEqual(len(areas), 1)
        self.assertLess(areas[0], 0)
        self.assertNotIn(0.8, mesh.vertices[0::3])


if __name__ == "__main__":
    unittest.main()
