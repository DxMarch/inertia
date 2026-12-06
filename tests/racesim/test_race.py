import unittest

from simulation.grand_prix.policy import Action, Observation

from inertia.racesim.race import RaceConfig, run_race


class SlowDriver:
    def __init__(self):
        self.observations: list[Observation] = []

    def choose_starting_tyre(self, race_info):
        self.race_info = race_info
        return "soft"

    def drive(self, observation):
        self.observations.append(observation)
        return Action(0.0, 1.0)


class RaceTest(unittest.TestCase):
    def test_short_race_gives_race_observations(self):
        driver = SlowDriver()
        result = run_race(driver, RaceConfig(track="Spielberg", laps=3, cutoff_s=3.0))
        self.assertEqual(driver.race_info["total_laps"], 3)
        obs = driver.observations[-1]
        self.assertEqual(obs.frame.shape, (240, 320, 3))
        self.assertEqual(obs.phase, "race")
        self.assertIsNotNone(obs.previous_frame)
        self.assertEqual(obs.situation.tyre_compound, "soft")
        self.assertEqual(obs.situation.total_laps, 3)
        self.assertTrue(any(reading.valid for reading in obs.opponents))
        self.assertEqual(result["cars"], 4)
        self.assertFalse(result["finished"])
        self.assertFalse(result["scores"])  # no pit stop


class PolicyOpponentTest(unittest.TestCase):
    def test_every_policy_car_gets_its_own_observations(self):
        made: list[SlowDriver] = []

        def factory():
            made.append(SlowDriver())
            return made[-1]

        result = run_race(SlowDriver(), RaceConfig(track="Spielberg", laps=3, cutoff_s=1.0), opponent_factory=factory)
        self.assertEqual(len(made), 3)
        self.assertTrue(all(driver.observations for driver in made))
        self.assertIn("opponent_latency_ms", result)
        self.assertTrue(all(row["policy"] for row in result["classification"]))


if __name__ == "__main__":
    unittest.main()
