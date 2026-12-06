import tempfile
import unittest
from pathlib import Path

from inertia.training.run_laps import lap_entry_point


class RunLapsTest(unittest.TestCase):
    def test_infers_cnn_entry_point_only_for_cnn_weights_and_compatible_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            cnn = source / "inertia/policy/cnn_driver.py"
            cnn.parent.mkdir(parents=True)
            weights = Path(tmp) / "weights"
            weights.mkdir()
            (weights / "inertia.weights.npz").touch()

            self.assertEqual(lap_entry_point(source, weights, None), "driver:Drive")
            cnn.touch()
            self.assertEqual(lap_entry_point(source, weights, None), "inertia.policy.cnn_driver:Driver")
            self.assertEqual(lap_entry_point(source, weights, "other:Drive"), "other:Drive")
            self.assertEqual(lap_entry_point(source, None, None), "driver:Drive")
            for selector in ("policy.txt", "learned-perception.pt"):
                staged = weights / selector
                staged.touch()
                self.assertEqual(lap_entry_point(source, weights, None), "driver:Drive")
                staged.unlink()
