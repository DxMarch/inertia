import tempfile
import unittest
from pathlib import Path

from inertia.training.dagger.driver import load_driver
from tests.policy.test_cnn import write_checkpoint


class LoadDriverTest(unittest.TestCase):
    def test_overrides_reach_the_traffic_layer_and_probe_is_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_checkpoint(Path(tmp))
            driver = load_driver(Path(tmp), speed_gain=1.2, traffic_headway_s=0.3)
        self.assertEqual(driver.config["speed_gain"], 1.2)
        self.assertEqual(driver.traffic.cfg["traffic_headway_s"], 0.3)
        self.assertEqual(driver.config["practice_probe"], 0.0)


if __name__ == "__main__":
    unittest.main()
