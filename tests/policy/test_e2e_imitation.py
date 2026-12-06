import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
from simulation.grand_prix.policy import OpponentReading

from inertia.perception.e2e_imitation import Drive as LegacyDrive
from inertia.policy.e2e_imitation import Driver
from inertia.policy.e2e_inputs import WEIGHTS_FILE, camera_input
from tests.test_driver import race_observation


class ImitationDriverTest(unittest.TestCase):
    def test_legacy_entry_point(self):
        self.assertIs(LegacyDrive, Driver)

    def test_godot_downsampling_matches_local_input(self):
        local = np.zeros((120, 160, 3), dtype=np.uint8)
        local[40:] = [11, 100, 250]
        godot = local.repeat(2, axis=0).repeat(2, axis=1)
        godot[80, 0] += 4
        expected = camera_input(local)
        expected[:, 0, 0] += 1
        result = camera_input(godot[None])
        self.assertEqual(result.shape, (1, 3, 80, 160))
        np.testing.assert_array_equal(result[0], expected)
        self.assertEqual(camera_input(np.zeros((32, 32, 3), dtype=np.uint8)).shape, expected.shape)

    def test_failed_load_names_required_checkpoint(self):
        with TemporaryDirectory() as directory, self.assertRaisesRegex(FileNotFoundError, WEIGHTS_FILE):
            Driver().load(Path(directory))

    def test_controls_and_pit_strategy(self):
        driver = Driver()
        driver._infer = Mock(return_value=(-0.5, 0.75))
        early = driver.drive(race_observation(lap=2, wear=0.05, stop_served=False))
        self.assertFalse(early.pit_request)
        near_pit = replace(
            race_observation(lap=9, wear=0.3, stop_served=False),
            tyre_wear=None,
            opponents=(
                OpponentReading(valid=True, longitudinal_m=2),
                OpponentReading(valid=True, longitudinal_m=-2),
                OpponentReading(),
                OpponentReading(),
            ),
        )
        first = driver.drive(near_pit)
        self.assertEqual((first.steering_rad, first.target_speed_mps), (-0.2, 5.25))
        _, state = driver._infer.call_args.args
        np.testing.assert_allclose(state, [4.0 / 7, 0.3, 0.25])
        self.assertTrue(first.pit_request)
        self.assertIn(first.pit_compound, ("soft", "hard"))
        again = driver.drive(race_observation(lap=9, wear=0.0, stop_served=False))
        self.assertTrue(again.pit_request)
        self.assertEqual(first.pit_compound, again.pit_compound)
        served = driver.drive(race_observation(lap=9, wear=0.0, stop_served=True, compound=first.pit_compound))
        self.assertFalse(served.pit_request)

    @unittest.skipUnless(find_spec("torch"), "optional training group not installed")
    def test_loads_scripted_policy(self):
        import torch

        from inertia.training.e2e_imitation import Policy

        with TemporaryDirectory() as directory:
            weights_dir = Path(directory)
            model = Policy().eval()
            for param in model.parameters():
                param.data.zero_()
            torch.jit.script(model).save(str(weights_dir / WEIGHTS_FILE))
            driver = Driver()
            driver.load(weights_dir)
            action = driver.drive(race_observation(lap=1, wear=0.0, stop_served=False))
        self.assertEqual((action.steering_rad, action.target_speed_mps), (0.0, 3.5))
