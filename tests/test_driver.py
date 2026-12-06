import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np
from simulation.grand_prix.policy import Action, CarState, Observation, RaceSituation

from driver import Drive
from inertia.driver import Driver
from inertia.lap_memory_driver import Driver as LapMemoryDriver
from inertia.learned_driver import Driver as LearnedDriver
from inertia.perception.cv_planner import DEFAULT_PARAMS, PlannerParams
from inertia.perception.e2e_imitation import Driver as ImitationDriver
from inertia.perception.learned import CHECKPOINT
from inertia.racing_line.driver import Driver as RacingLineDriver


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
            selector.write_text("racing-line")
            with patch("inertia.learned_driver.Perception"):
                driver.load(weights)
            self.assertIs(type(driver._policy), RacingLineDriver)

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

    def test_all_selectable_policies_request_a_second_dry_compound_until_served(self):
        def load_imitation(policy, weights_dir):
            policy._infer = lambda frame, state: (0.0, 0.5)

        policies = (
            "cv-planner-tuned",
            "cv-planner-untuned",
            "learned-perception",
            "lap-memory",
            "e2e-imitation",
            "racing-line",
        )
        dry_compounds = {"soft", "medium", "hard"}
        with (
            tempfile.TemporaryDirectory() as root,
            patch("inertia.learned_driver.Perception") as perception,
            patch.object(ImitationDriver, "load", autospec=True, side_effect=load_imitation),
        ):
            perception.return_value.predict.return_value = (0.0, 0.0)
            weights = Path(root)
            for name in policies:
                with self.subTest(policy=name):
                    (weights / "policy.txt").write_text(name)
                    driver = Drive()
                    driver.load(weights)
                    starting = driver.choose_starting_tyre({"total_laps": 10})
                    self.assertIn(starting, dry_compounds)

                    observation = race_observation(lap=9, wear=0.0, stop_served=False, compound=starting)
                    first = driver.drive(observation)
                    self.assertTrue(first.pit_request)
                    self.assertIn(first.pit_compound, dry_compounds - {starting})

                    pending = replace(
                        observation.situation, pit_requested=True, pit_compound_requested=first.pit_compound
                    )
                    held = driver.drive(replace(observation, tick=101, situation=pending))
                    self.assertTrue(held.pit_request)
                    self.assertEqual(held.pit_compound, first.pit_compound)

                    served = replace(
                        pending,
                        pit_requested=False,
                        mandatory_stop_served=True,
                        tyre_compound=first.pit_compound,
                        compounds_used=(starting, first.pit_compound),
                        two_compound_satisfied=True,
                    )
                    self.assertFalse(driver.drive(replace(observation, tick=102, situation=served)).pit_request)

    def test_residual_ppo_requires_explicit_selection_and_actor(self):
        residual = ModuleType("inertia.perception.learned_residual")
        residual.Driver = Mock()
        with tempfile.TemporaryDirectory() as root, patch.dict(sys.modules, {residual.__name__: residual}):
            weights = Path(root)
            (weights / CHECKPOINT).touch()
            actor = weights / "actor.pt"
            actor.touch()
            driver = Drive()
            with patch("inertia.learned_driver.Perception"):
                driver.load(weights)
            self.assertIs(type(driver._policy), LearnedDriver)
            residual.Driver.assert_not_called()

            actor.unlink()
            (weights / "policy.txt").write_text("learned-residual-ppo")
            with self.assertRaisesRegex(FileNotFoundError, "requires actor.pt"):
                driver.load(weights)
            residual.Driver.assert_not_called()

            actor.touch()
            driver.load(weights)
            residual.Driver.return_value.load.assert_called_once_with(weights)
            observation = race_observation(lap=9, wear=0.0, stop_served=False)
            self.assertIs(driver.drive(observation), residual.Driver.return_value.drive.return_value)
            residual.Driver.return_value.drive.assert_called_once_with(observation)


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
