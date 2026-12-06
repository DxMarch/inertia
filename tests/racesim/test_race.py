import unittest

from inertia.contract import Action, Observation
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


class ContactTest(unittest.TestCase):
    PARAMS = {"length": 0.58, "width": 0.31}

    def _pair(self, rear_speed: float, front_speed: float, gap_m: float = 0.55, front_retired: bool = False):
        import types

        import numpy as np

        from inertia.racesim.race import Car

        rear, front = Car(0, (255, 0, 0), "medium"), Car(1, (0, 0, 255), "medium")
        if front_retired:
            front.retired = "damage"
        agents = []
        for x, speed in ((0.0, rear_speed), (gap_m, front_speed)):
            state = np.zeros(7)
            state[0], state[3] = x, speed
            agents.append(types.SimpleNamespace(state=state, params=self.PARAMS))
        return [rear, front], agents

    def _hit(self, rear_speed: float, front_speed: float, **kwargs):
        from inertia.racesim.race import RaceConfig, _contacts

        cars, agents = self._pair(rear_speed, front_speed, **kwargs)
        _contacts(cars, agents, RaceConfig(), 1.0)
        return cars, agents

    def test_touching_cars_are_pushed_apart(self):
        from inertia.racesim.race import _overlap

        cars, agents = self._hit(3.0, 3.0)
        self.assertIsNone(_overlap(agents[0].state, self.PARAMS, agents[1].state, self.PARAMS))
        self.assertLess(agents[0].state[0], 0.0)
        self.assertGreater(agents[1].state[0], 0.55)
        self.assertAlmostEqual(agents[0].state[3], 3.0)  # same speed: no impact, no damage
        self.assertEqual([c.damage for c in cars], [0.0, 0.0])
        self.assertEqual([c.contact_strikes for c in cars], [1, 1])

    def test_cars_apart_do_not_touch(self):
        cars, agents = self._hit(5.0, 1.0, gap_m=0.7)
        self.assertEqual(agents[0].state[3], 5.0)
        self.assertEqual([c.strikes for c in cars], [0, 0])

    def test_rear_end_exchanges_speed_and_keeps_momentum(self):
        cars, agents = self._hit(5.0, 2.0)
        rear, front = agents[0].state[3], agents[1].state[3]
        self.assertLess(rear, front)
        self.assertAlmostEqual(rear + front, 7.0)
        self.assertGreater(cars[0].damage, 0.0)
        self.assertEqual(cars[0].damage, cars[1].damage)

    def test_damage_and_speed_loss_scale_with_impact_speed(self):
        slow_cars, slow = self._hit(3.0, 2.0)
        fast_cars, fast = self._hit(6.0, 2.0)
        self.assertGreater(fast_cars[0].damage, slow_cars[0].damage)
        self.assertGreater(6.0 - fast[0].state[3], 3.0 - slow[0].state[3])
        nudge_cars, _ = self._hit(2.4, 2.0)
        self.assertEqual(nudge_cars[0].damage, 0.0)  # a gentle touch is still a strike, without damage
        self.assertEqual(nudge_cars[0].contact_strikes, 1)

    def test_retired_car_is_a_static_obstacle(self):
        cars, agents = self._hit(5.0, 0.0, front_retired=True)
        self.assertEqual(agents[1].state[0], 0.55)
        self.assertEqual(agents[1].state[3], 0.0)
        self.assertEqual(agents[0].state[3], 0.0)  # all the impact goes into the moving car
        self.assertLess(agents[0].state[0], 0.55 - 0.58)
        self.assertEqual((cars[0].contact_strikes, cars[0].damage), (1, 0.2))
        self.assertEqual((cars[1].strikes, cars[1].damage), (0, 0.0))

    def test_car_retired_by_an_impact_is_parked(self):
        cars, agents = self._pair(6.0, 0.0)
        cars[0].damage = 0.99
        from inertia.racesim.race import RaceConfig, _contacts

        _contacts(cars, agents, RaceConfig(keep_retired=True), 1.0)
        self.assertEqual(cars[0].retired, "damage")
        self.assertEqual(agents[0].state[3], 0.0)

    def test_cleared_car_is_not_hit(self):
        cars, agents = self._pair(5.0, 0.0, front_retired=True)
        cars[1].cleared = True
        from inertia.racesim.race import RaceConfig, _contacts

        _contacts(cars, agents, RaceConfig(), 1.0)
        self.assertEqual((agents[0].state[3], cars[0].strikes), (5.0, 0))

    def test_car_cleared_by_an_impact_hits_nothing_else(self):
        import types

        import numpy as np

        from inertia.racesim.race import Car, RaceConfig, _contacts

        cars, agents = self._pair(6.0, 0.0)
        cars[0].damage = 0.99
        cars.append(Car(2, (0, 255, 0), "medium"))
        state = np.zeros(7)
        state[0] = -0.55
        agents.append(types.SimpleNamespace(state=state, params=self.PARAMS))
        _contacts(cars, agents, RaceConfig(), 1.0)
        self.assertTrue(cars[0].cleared)
        self.assertEqual(cars[2].strikes, 0)
        self.assertEqual(cars[2].damage, 0.0)

    def test_repeated_touches_within_a_second_are_one_incident(self):
        from inertia.racesim.race import RaceConfig, _contacts

        cars, agents = self._pair(3.0, 3.0)
        config = RaceConfig()
        for now in (1.0, 1.5):
            agents[1].state[0] = agents[0].state[0] + 0.55
            _contacts(cars, agents, config, now)
        self.assertEqual(cars[0].contact_strikes, 1)
        agents[1].state[0] = agents[0].state[0] + 0.55
        _contacts(cars, agents, config, 3.0)
        self.assertEqual(cars[0].contact_strikes, 2)

    def test_hard_hits_retire_on_damage(self):
        from inertia.racesim.race import RaceConfig, _contacts

        cars, agents = self._pair(6.0, 0.0, front_retired=True)
        cars[0].damage = 0.9
        _contacts(cars, agents, RaceConfig(), 1.0)
        self.assertEqual(cars[0].retired, "damage")

    def test_side_impact_pushes_sideways(self):
        import math

        from inertia.racesim.race import RaceConfig, _contacts

        cars, agents = self._pair(4.0, 0.0, gap_m=0.0)
        agents[0].state[1], agents[0].state[4] = -0.3, math.pi / 2  # car 0 drives into car 1's side
        _contacts(cars, agents, RaceConfig(), 1.0)
        self.assertLess(agents[0].state[1], -0.3)
        self.assertGreater(agents[1].state[1], 0.0)
        self.assertLess(agents[0].state[3], 4.0)
        self.assertGreater(cars[1].damage, 0.0)
