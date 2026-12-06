import unittest

import numpy as np
from simulation.grand_prix.policy import Action, CarState, Observation, RaceSituation

from inertia.driver import Driver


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
