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
        self.assertFalse(any(reading.valid for reading in obs.opponents))
        self.assertEqual(obs.situation.position, 1)
        self.assertFalse(result["finished"])
        self.assertFalse(result["scores"])  # no pit stop


class PitLaneTest(unittest.TestCase):
    def test_server_drives_the_stop_like_the_practice_telemetry(self):
        import types

        import numpy as np

        from inertia.racesim.pit import PHASES, pit_lane
        from inertia.racesim.race import Car, _pit_lane
        from inertia.racesim.track import RaceTrack

        track = RaceTrack.load("Silverstone")
        car = Car(0, (255, 0, 0), "medium")
        car.pit_requested, car.pit_compound, car.wear, car.pit_status = True, "hard", 0.5, "entering"
        agent = types.SimpleNamespace(state=np.zeros(7))
        t, dt, time_in = 0.0, 0.01, {}
        while car.pit_status != "complete" and t < 60:
            time_in[car.pit_status] = time_in.get(car.pit_status, 0.0) + dt
            _pit_lane(car, agent, track, t, dt)
            t += dt
        self.assertEqual((car.stops, car.compound, car.wear, car.pit_requested), (1, "hard", 0.0, False))
        for name, _, duration in PHASES:
            self.assertAlmostEqual(time_in[name], duration, delta=0.05)
        lane = pit_lane(track)
        self.assertAlmostEqual(lane.approach_s, 84.0)
        self.assertAlmostEqual(lane.lateral_m, -2.77, delta=0.05)  # telemetry: 2.77 m off the centreline
        self.assertAlmostEqual(track.geometry.project(agent.state[0], agent.state[1]).lateral_m, 0.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
