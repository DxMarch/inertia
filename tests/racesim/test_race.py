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


class PitLaneTest(unittest.TestCase):
    def test_pit_lane_stops_in_the_box_and_rejoins(self):
        import math
        import types

        import numpy as np

        from inertia.racesim.race import Car, RaceConfig, _pit_lane
        from inertia.racesim.track import RaceTrack
        from inertia.racesim.venue import pit_lane

        track, config = RaceTrack.load("Spielberg"), RaceConfig(track="Spielberg")
        car = Car(0, (255, 0, 0), "medium")
        car.pit_requested, car.pit_compound, car.wear = True, "hard", 0.5
        car.pit_until = math.inf
        agent = types.SimpleNamespace(state=np.zeros(7))
        t, dt, stopped = 0.0, 0.01, 0.0
        while car.pit_until is not None and t < 60:
            _pit_lane(car, agent, track, config, t, dt)
            stopped += dt if agent.state[3] == 0 else 0.0
            t += dt
        self.assertIsNone(car.pit_until)
        self.assertEqual((car.stops, car.compound, car.wear), (1, "hard", 0.0))
        self.assertAlmostEqual(stopped, config.pit_box_s, delta=0.05)
        expected = pit_lane(track).length_m / config.pit_speed_mps + config.pit_box_s
        self.assertAlmostEqual(t, expected, delta=0.1)


class BotPitTest(unittest.TestCase):
    def test_bot_requests_its_stop_for_the_lap_it_reaches_the_box(self):
        from inertia.racesim.race import Car, RaceConfig, _bot_pit

        config = RaceConfig(track="Spielberg", laps=4, pit_window=(2, 3))
        car = Car(0, (255, 0, 0), "medium")
        car.wear = 0.9
        _bot_pit(car, 1, config, 1000.0)
        self.assertFalse(car.pit_requested)
        _bot_pit(car, 2, config, 1000.0)
        self.assertTrue(car.pit_requested)
        self.assertNotEqual(car.pit_compound, "medium")
