import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from simulation.grand_prix.policy import Action, CarState, Observation, RaceSituation

from inertia.driver import CONFIG_FILE, Driver
from tests.policy.test_cnn import write_checkpoint


def race_observation(*, lap: int, wear: float, stop_served: bool, compound: str = "medium") -> Observation:
    situation = RaceSituation(
        3,
        lap,
        10,
        2.0,
        3.0,
        0.8,
        True,
        "pending",
        False,
        stop_served,
        tyre_compound=compound,
        tyre_age_laps=float(lap),
        compounds_used=("medium", compound) if stop_served else (compound,),
        track_degradation=1.0,
        track_abrasion=1.0,
        two_compound_satisfied=stop_served and compound != "medium",
    )
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    return Observation(frame, 4.0, 100, "race", wear, situation=situation, car_state=CarState(0.0, wear, 0, compound))


class DriverTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        write_checkpoint(self.dir)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def load(self, **config: object) -> Driver:
        if config:
            (self.dir / CONFIG_FILE).write_text(json.dumps(config))
        driver = Driver()
        driver.load(self.dir)
        return driver

    def test_loads_checkpoint_and_returns_action(self):
        action = self.load().drive(race_observation(lap=1, wear=0.05, stop_served=False))
        self.assertIsInstance(action, Action)
        self.assertTrue(np.isfinite(action.steering_rad))
        self.assertGreaterEqual(action.target_speed_mps, 0.0)
        self.assertFalse(action.pit_request)

    def test_action_is_smoothed_and_clamped(self):
        driver = self.load(speed_gain=10.0, speed_cap=6.0, steer_rate=0.1)
        assert driver.policy is not None
        with mock.patch.object(driver.policy, "predict", return_value=(0.4, 5.0)):
            action = driver.drive(race_observation(lap=1, wear=0.05, stop_served=False))
        self.assertAlmostEqual(action.steering_rad, 0.1)  # EMA gives 0.2, rate limit 0.1
        self.assertAlmostEqual(action.target_speed_mps, 6.0)  # 50 m/s scaled by grip, then capped

    def test_non_finite_prediction_holds_steering_at_lost_speed(self):
        driver = self.load()
        assert driver.policy is not None
        observation = race_observation(lap=1, wear=0.05, stop_served=False)
        with mock.patch.object(driver.policy, "predict", return_value=(0.2, 3.0)):
            steer = driver.drive(observation).steering_rad
        with mock.patch.object(driver.policy, "predict", return_value=(float("nan"), 3.0)):
            action = driver.drive(observation)
        self.assertEqual(action.steering_rad, steer)
        self.assertEqual(action.target_speed_mps, 1.5)

    def test_keeps_requesting_stop_until_served(self):
        driver = self.load()
        first = driver.drive(race_observation(lap=9, wear=0.3, stop_served=False))
        self.assertTrue(first.pit_request)
        self.assertIn(first.pit_compound, ("soft", "hard"))
        # Still requested on later ticks, even with fresh-looking tyres, until the stop is served.
        again = driver.drive(race_observation(lap=9, wear=0.0, stop_served=False))
        self.assertTrue(again.pit_request)
        self.assertEqual(again.pit_compound, first.pit_compound)
        served = driver.drive(race_observation(lap=9, wear=0.0, stop_served=True, compound=first.pit_compound))
        self.assertFalse(served.pit_request)

    def test_loads_round_configs_with_traffic_keys(self):
        # driver_config.json of d0-all (crawall/inertia@3046d61).
        driver = self.load(speed_cap=8.0, lost_speed=1.5, policy="learned", steer_ema=0.8, speed_gain=1.0, traffic=True)
        self.assertEqual(driver.traffic.cfg["traffic"], 1.0)
        self.assertEqual(driver.config["steer_ema"], 0.8)

    def test_rejects_missing_weights_and_bad_config(self):
        with self.assertRaises(FileNotFoundError):
            Driver().load(None)
        with self.assertRaises(ValueError):
            self.load(speed_gian=1.2)
        (self.dir / CONFIG_FILE).unlink()
        (self.dir / "inertia.weights.npz").unlink()
        with self.assertRaises(FileNotFoundError):
            self.load()


if __name__ == "__main__":
    unittest.main()
