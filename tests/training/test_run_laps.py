import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from simulation.grand_prix.policy import Observation

from inertia.policy.cnn_driver import CONFIG_FILE, Driver
from inertia.training.paths import REPO
from inertia.training.run_laps import CNN_ENTRY_POINT, lap_entry_point, lap_weights
from tests.policy.test_cnn import write_checkpoint


class RunLapsTest(unittest.TestCase):
    def test_cli_starts_without_simulator_or_model_dependencies(self):
        result = subprocess.run(
            [sys.executable, "-E", "-S", "-m", "inertia.training.run_laps", "--help"],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--entry-point", result.stdout)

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

    def test_cnn_lap_staging_disables_probe_without_modifying_submission_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "weights"
            weights.mkdir()
            write_checkpoint(weights)
            original = weights / CONFIG_FILE
            knobs = {"speed_gain": 0.9, "practice_probe": True}
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            for prefix in ("default", "configured"):
                with self.subTest(prefix=prefix):
                    if prefix == "configured":
                        original.write_text(json.dumps(knobs))
                    staged = lap_weights(weights, CNN_ENTRY_POINT, root / prefix)
                    driver = Driver()
                    driver.load(staged)
                    for tick, probe_speed in enumerate((2.24032, 2.0)):
                        action = driver.drive(Observation(frame, 0.0, tick, "practice"))
                        self.assertNotAlmostEqual(action.target_speed_mps, probe_speed)
                    if prefix == "configured":
                        self.assertEqual(json.loads(original.read_text()), knobs)
                        self.assertEqual(driver.config["speed_gain"], 0.9)
                    else:
                        self.assertFalse(original.exists())
            self.assertIs(lap_weights(weights, "driver:Drive", root / "unused"), weights)
