import unittest

import numpy as np

from inertia.sim import circuits


class CircuitsTest(unittest.TestCase):
    def test_bundled_loads(self):
        spa = circuits.load("spa")
        self.assertEqual(spa.name, "Spa")
        self.assertAlmostEqual(spa.length_m, 560.0, delta=1.0)

    def test_generate_is_deterministic(self):
        a, b = circuits.load("random:3"), circuits.generate(3)
        np.testing.assert_array_equal(a.centerline, b.centerline)
        self.assertEqual(a.runoff, b.runoff)
        self.assertFalse(np.array_equal(a.centerline, circuits.generate(4).centerline))

    def test_generated_circuits_resemble_bundled_ones(self):
        for seed in range(5):
            circuit = circuits.generate(seed)
            line = circuit.centerline
            spacing = np.hypot(*(np.roll(line[:, :2], -1, axis=0) - line[:, :2]).T)
            self.assertTrue(np.allclose(spacing, circuits.SPACING_M, atol=0.02), seed)
            self.assertTrue(300 <= circuit.length_m <= 600, seed)
            self.assertLessEqual(np.abs(circuit.curvature()).max(), 1.2)
            self.assertTrue(np.all((line[:, 2:] >= 0.6) & (line[:, 2:] <= 1.3)))
            self.assertGreaterEqual(circuits._min_clearance(line[:, 0], line[:, 1], 62), 4.2)
            self.assertEqual(tuple(line[0, :2]), (0.0, 0.0))

    def test_assets_build_for_generated_circuit(self):
        assets = circuits.to_assets(circuits.generate(1))
        occupancy = assets.track.occupancy_map
        self.assertGreater(occupancy.size, 1000)
        self.assertTrue(np.any(occupancy == 255) and np.any(occupancy == 0))


if __name__ == "__main__":
    unittest.main()
