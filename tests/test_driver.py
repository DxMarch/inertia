import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from simulation.grand_prix.policy import Action, CarState, Observation, RaceSituation

from driver import Drive
from inertia.driver import Driver
from inertia.lap_memory_driver import Driver as LapMemoryDriver
from inertia.learned_driver import Driver as LearnedDriver
from inertia.perception.cv_planner import DEFAULT_PARAMS, PlannerParams
from inertia.perception.e2e_imitation import Driver as ImitationDriver
from inertia.perception.learned import CHECKPOINT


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


class OfficialDriveTest(unittest.TestCase):
    def test_defaults_to_tuned_planner_without_weights_and_keeps_pit_logic(self):
        driver = Drive()
        driver.load(None)
        self.assertEqual(driver._policy.planner.params, DEFAULT_PARAMS)
        baseline = Driver()
        race_info = {"track_length_m": 500.0, "total_laps": 10}
        self.assertEqual(driver.choose_starting_tyre(race_info), baseline.choose_starting_tyre(race_info))
        self.assertEqual(driver._policy.track_length_m, 500.0)
        self.assertTrue(driver.drive(race_observation(lap=9, wear=0.3, stop_served=False)).pit_request)

    def test_staged_policy_can_override_the_learned_default(self):
        driver = Drive()
        with tempfile.TemporaryDirectory() as root:
            weights = Path(root)
            (weights / CHECKPOINT).touch()
            with patch("inertia.learned_driver.Perception") as perception:
                driver.load(weights)
                self.assertIs(type(driver._policy), LearnedDriver)
                perception.assert_called_once_with(weights)

            selector = weights / "policy.txt"
            selector.write_text("cv-planner-untuned\n")
            driver.load(weights)
            self.assertEqual(driver._policy.planner.params, PlannerParams())
            selector.write_text("cv-planner-tuned")
            driver.load(weights)
            self.assertEqual(driver._policy.planner.params, DEFAULT_PARAMS)

            for name, policy in (("e2e-imitation", ImitationDriver), ("lap-memory", LapMemoryDriver)):
                with self.subTest(policy=name), patch.object(policy, "load") as load:
                    selector.write_text(name)
                    driver.load(weights)
                    self.assertIs(type(driver._policy), policy)
                    load.assert_called_once_with(weights)

            selector.write_text("learned-perception")
            with patch("inertia.learned_driver.Perception"):
                driver.load(weights)
            self.assertIs(type(driver._policy), LearnedDriver)
            selector.write_text("unknown")
            with self.assertRaisesRegex(ValueError, "unknown policy in policy.txt"):
                driver.load(weights)


class DriverTest(unittest.TestCase):
    def test_loads_without_weights_and_returns_action(self):
        driver = Driver()
        driver.load(None)
        action = driver.drive(race_observation(lap=1, wear=0.05, stop_served=False))
        self.assertIsInstance(action, Action)
        self.assertTrue(np.isfinite(action.steering_rad))
        self.assertGreaterEqual(action.target_speed_mps, 0.0)
        self.assertFalse(action.pit_request)

    def test_keeps_requesting_stop_until_served(self):
        driver = Driver()
        driver.load(None)
        first = driver.drive(race_observation(lap=9, wear=0.3, stop_served=False))
        self.assertTrue(first.pit_request)
        self.assertIn(first.pit_compound, ("soft", "hard"))
        # Still requested on later ticks, even with fresh-looking tyres, until the stop is served.
        again = driver.drive(race_observation(lap=9, wear=0.0, stop_served=False))
        self.assertTrue(again.pit_request)
        self.assertEqual(again.pit_compound, first.pit_compound)
        served = driver.drive(race_observation(lap=9, wear=0.0, stop_served=True, compound=first.pit_compound))
        self.assertFalse(served.pit_request)


if __name__ == "__main__":
    unittest.main()
