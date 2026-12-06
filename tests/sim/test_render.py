import unittest
from dataclasses import replace

import numpy as np
from simulation.grand_prix.race import TrackGeometry

from inertia.sim import circuits, render


class RenderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.circuit = circuits.load("zandvoort")
        cls.assets = circuits.to_assets(cls.circuit)
        cls.builder = render.TextureBuilder(cls.circuit.centerline, cls.assets.runoff, res=0.05)
        cls.geometry = TrackGeometry(*cls.circuit.centerline.T)

    def frame(self, palette, s=100.0, width=160, height=120):
        texture, origin = self.builder.paint(palette)
        camera = render.camera(texture, origin, palette, width, height)
        return camera.render(*self.geometry.point_at(s))

    def test_frame_shape_and_type(self):
        for size in ((160, 120), (320, 240)):
            frame = self.frame(render.LOCAL, width=size[0], height=size[1])
            self.assertEqual(frame.shape, (size[1], size[0], 3))
            self.assertEqual(frame.dtype, np.uint8)

    def test_measure_recovers_palette_colours(self):
        palette = render.PALETTES["godot-ochre"]
        frames = np.stack([self.frame(palette, s) for s in (20.0, 120.0, 220.0)])
        measured = render.measure(frames)
        np.testing.assert_allclose(measured["road"], palette.tarmac, atol=12)
        np.testing.assert_allclose(measured["ground"], palette.ground, atol=25)

    def test_measure_finds_tinted_tarmac(self):
        # Godot often tints the tarmac (here violet, B − G = 20); an R ≈ G ≈ B test misses it.
        palette = replace(render.PALETTES["godot-green"], tarmac=(95, 85, 105))
        frames = np.stack([self.frame(palette, s, 320, 240) for s in (20.0, 120.0)])
        measured = render.measure(frames)
        np.testing.assert_allclose(measured["road"], palette.tarmac, atol=8)
        np.testing.assert_allclose(measured["ground"], palette.ground, atol=12)

    def test_random_palettes_cover_tinted_tarmac(self):
        tints = np.array([render.palette("random", seed).tarmac for seed in range(200)])
        self.assertGreater((tints[:, 0] - tints[:, 1]).max(), 15)  # mauve
        self.assertGreater((tints[:, 2] - tints[:, 1]).max(), 15)  # violet
        self.assertLess((tints[:, 2] - tints[:, 1]).min(), -15)  # brown

    def test_road_follows_per_point_width(self):
        # Zandvoort's half-width varies from 0.59 to 1.29 m; the road class must too.
        builder = self.builder
        for index in (int(np.argmin(self.circuit.centerline[:, 2])), int(np.argmax(self.circuit.centerline[:, 2]))):
            x, y, right = self.circuit.centerline[index, :3]
            normal = render._normals(self.circuit.centerline[:, :2])[index]
            for offset, expected in ((right - 0.1, render.ROAD), (right + 0.15, render.GROUND)):
                px, py = np.array([x, y]) - normal * offset
                row, col = int((py - builder.y0) / builder.res), int((px - builder.x0) / builder.res)
                self.assertEqual(builder.plain[row, col], expected, (index, offset))

    def test_random_palette_is_deterministic(self):
        self.assertEqual(render.palette("random", 5), render.palette("random", 5))
        self.assertNotEqual(render.palette("random", 5), render.palette("random", 6))
        with self.assertRaises(ValueError):
            render.palette("nope")


if __name__ == "__main__":
    unittest.main()
