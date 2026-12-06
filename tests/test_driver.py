import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from simulation.grand_prix.policy import Action, CarState, Observation, RaceSituation

from inertia.driver import CONFIG_FILE, Driver
from tests.policy.test_cnn import write_checkpoint


def race_observation(
    *, lap: int, wear: float, stop_served: bool, compound: str = "medium", window_open: bool = True
) -> Observation:
    situation = RaceSituation(
        3,
        lap,
        10,
        2.0,
        3.0,
        0.8,
        window_open,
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
        action = self.load().drive(race_observation(lap=1, wear=0.05, stop_served=False, window_open=False))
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
        driver = self.load(pit_early=False)
        first = driver.drive(race_observation(lap=9, wear=0.3, stop_served=False))
        self.assertTrue(first.pit_request)
        self.assertIn(first.pit_compound, ("soft", "hard"))
        # Still requested on later ticks, even with fresh-looking tyres, until the stop is served.
        again = driver.drive(race_observation(lap=9, wear=0.0, stop_served=False))
        self.assertTrue(again.pit_request)
        self.assertEqual(again.pit_compound, first.pit_compound)
        served = driver.drive(race_observation(lap=9, wear=0.0, stop_served=True, compound=first.pit_compound))
        self.assertFalse(served.pit_request)

    def test_pit_early_stops_when_the_window_opens(self):
        driver = self.load()
        self.assertFalse(
            driver.drive(race_observation(lap=1, wear=0.0, stop_served=False, window_open=False)).pit_request
        )
        first = driver.drive(race_observation(lap=2, wear=0.0, stop_served=False))
        self.assertTrue(first.pit_request)
        self.assertIn(first.pit_compound, ("soft", "hard"))  # not the medium we run on
        # Keeps asking, even after the window closes, until the stop is served.
        again = driver.drive(race_observation(lap=10, wear=0.0, stop_served=False, window_open=False))
        self.assertEqual((again.pit_request, again.pit_compound), (True, first.pit_compound))
        served = driver.drive(race_observation(lap=3, wear=0.0, stop_served=True, compound=first.pit_compound))
        self.assertFalse(served.pit_request)

    def test_pit_early_off_waits_for_the_tyre_strategy(self):
        driver = self.load(pit_early=False)
        self.assertFalse(driver.drive(race_observation(lap=2, wear=0.0, stop_served=False)).pit_request)

    def test_practice_probe_encodes_the_frame(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        frame[:60] = (200, 50, 50)  # red quarter
        frame[60:90] = (40, 180, 40)  # green eighth
        driver = self.load()
        first = driver.drive(Observation(frame, 0.0, 0, "practice"))
        self.assertAlmostEqual(first.target_speed_mps, 2.0 + 240 / 1000 + 320 / 1e6)
        self.assertAlmostEqual(first.steering_rad, float(frame.mean()) / 1e4)
        second = driver.drive(Observation(frame, 0.0, 1, "practice"))
        self.assertAlmostEqual(second.target_speed_mps, 2.25)
        self.assertAlmostEqual(second.steering_rad, 0.125 / 100)
        assert driver.policy is not None
        with mock.patch.object(driver.policy, "predict", return_value=(0.0, 3.0)) as predict:
            driver.drive(Observation(frame, 0.0, 2, "practice"))
        predict.assert_called_once()  # third call drives

    def test_practice_probe_only_in_practice_and_can_be_switched_off(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        for driver, phase in ((self.load(), "race"), (self.load(practice_probe=False), "practice")):
            assert driver.policy is not None
            with mock.patch.object(driver.policy, "predict", return_value=(0.0, 3.0)) as predict:
                driver.drive(Observation(frame, 0.0, 0, phase))
            predict.assert_called_once()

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


def test_adaptive_gain_rises_clean_and_backs_off_on_strikes():
    from types import SimpleNamespace

    from inertia.driver import Driver

    d = Driver()
    d.config.update(adaptive_gain=1.0, speed_gain=0.95, gain_raise_m=10.0)
    d._reset_gain()

    def obs(strikes):
        return SimpleNamespace(car_state=SimpleNamespace(track_limit_strikes=strikes), speed_mps=5.0)

    for _ in range(20):  # 20 steps * 0.25 m = 5 m... 5 m/s * 0.05 s = 0.25 m per step
        d._adapt_gain(obs(0))
    assert d.gain > 0.95
    g = d.gain
    d._adapt_gain(obs(1))
    assert d.gain == max(0.8, g - 0.1)
    for _ in range(200):
        d._adapt_gain(obs(2))
    assert d.gain <= max(0.8, g - 0.1) + 0.02 * 1  # frozen at 2 strikes (no rise after the drop)
    d._adapt_gain(SimpleNamespace(car_state=None, speed_mps=5.0))  # missing fields: no crash
