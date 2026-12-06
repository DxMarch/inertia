import unittest
from unittest.mock import patch

import numpy as np
from simulation.grand_prix.policy import Action, Observation

from inertia.racesim.race import CONTROL_HZ, RaceConfig, run_race
from inertia.racesim.track import RaceTrack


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
        result = run_race(driver, RaceConfig(track="Spielberg", laps=3, opponents=3, cutoff_s=3.0))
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

    def test_standing_grid_and_lights_out(self):
        driver = SlowDriver()
        config = RaceConfig(opponents=3, grid_slot=2, seed=0, cutoff_s=0.6, random_look=False)
        lights: list[int] = []
        poses: list[np.ndarray] = []

        def capture(tick, cars, positions):
            poses.append(positions.copy())

        result = run_race(driver, config, on_tick=capture, on_start_lights=lights.append)

        geometry = RaceTrack.load(config.track).geometry
        expected = np.array(
            [geometry.point_at(s, offset) for s, offset in ((-0.75, 0.4), (-0.85, -0.4), (-2.35, 0.4), (-2.45, -0.4))],
        )
        np.testing.assert_allclose(poses[0][:, :2], expected[:, :2])
        yaw_error = (poses[0][:, 2] - expected[:, 2] + np.pi) % (2 * np.pi) - np.pi
        np.testing.assert_allclose(yaw_error, 0.0, atol=1e-6)
        self.assertEqual(driver.observations[0].situation.position, 3)
        lights_out = len(lights) - 1
        one_second = int(CONTROL_HZ)
        self.assertEqual(lights[: 4 * one_second], [count for count in range(1, 5) for _ in range(one_second)])
        self.assertEqual(lights[4 * one_second : lights_out], [5] * (lights_out - 4 * one_second))
        self.assertGreaterEqual(lights_out, 4.5 * CONTROL_HZ)
        self.assertLessEqual(lights_out, 5.5 * CONTROL_HZ)
        self.assertEqual(lights[-1], 0)
        for pose, observation in zip(poses[: lights_out + 1], driver.observations, strict=False):
            np.testing.assert_array_equal(pose, poses[0])
            self.assertEqual(observation.speed_mps, 0.0)
        first_motion = [
            next(tick for tick, pose in enumerate(poses) if np.linalg.norm(pose[car, :2] - poses[0][car, :2]) > 1e-6)
            for car in range(4)
        ]
        self.assertEqual(first_motion[2], lights_out + 1)
        reaction_ticks = {first_motion[car] - first_motion[2] for car in (0, 1, 3)}
        self.assertGreater(len(reaction_ticks), 1)
        self.assertTrue(all(3 <= ticks <= 7 for ticks in reaction_ticks))
        self.assertAlmostEqual(result["sim_time_s"], config.cutoff_s, delta=0.02)


class PolicyOpponentTest(unittest.TestCase):
    def test_every_policy_car_gets_its_own_observations(self):
        made: list[SlowDriver] = []

        def factory():
            made.append(SlowDriver())
            return made[-1]

        result = run_race(
            SlowDriver(), RaceConfig(track="Spielberg", laps=3, opponents=3, cutoff_s=1.0), opponent_factory=factory
        )
        self.assertEqual(len(made), 3)
        self.assertTrue(all(driver.observations for driver in made))
        self.assertIn("opponent_latency_ms", result)
        self.assertTrue(all(row["policy"] for row in result["classification"]))

    def test_policy_opponents_launch_at_lights_out(self):
        drivers = [SlowDriver(), SlowDriver()]
        result = run_race(
            drivers[0],
            RaceConfig(opponents=1, cutoff_s=0.2, start_light_count=1, start_hold_s=(0.1, 0.1)),
            opponent_factory=lambda: drivers[1],
        )
        for driver in drivers:
            first_motion = next(obs.tick for obs in driver.observations if obs.speed_mps > 0)
            self.assertEqual(first_motion, 3)  # two red ticks, lights out, then motion on the next tick
        self.assertTrue(all(row["policy"] for row in result["classification"]))

    @patch("inertia.racesim.race.RaceCamera")
    def test_stalled_opponent_is_removed_from_driver_views_but_visible_to_broadcast(self, camera):
        camera.return_value.render.return_value = np.zeros((240, 320, 3), dtype=np.uint8)
        lights: list[int] = []
        retirement_ticks: list[int] = []
        observations: list[Observation] = []

        def drive(observation):
            observations.append(observation)
            return Action(0.0, 0.5)

        def capture(tick, cars, poses):
            if cars[1].retired:
                self.assertEqual(cars[1].retired, "stalled")
                self.assertTrue(cars[1].cleared)
                self.assertEqual(poses.shape, (2, 3))
                retirement_ticks.append(tick)

        result = run_race(
            drive,
            RaceConfig(opponents=1, grid_slot=0, cutoff_s=20.15, keep_retired=True),
            opponent_factory=lambda: lambda obs: Action(0.0, 0.0),
            on_tick=capture,
            on_start_lights=lights.append,
        )
        lights_out = len(lights) - 1
        first_retired_tick = lights_out + int(20 * CONTROL_HZ)
        self.assertEqual(retirement_ticks[0], first_retired_tick)
        self.assertTrue(any(reading.valid for reading in observations[first_retired_tick - 1].opponents))
        self.assertFalse(any(reading.valid for reading in observations[first_retired_tick].opponents))
        views = camera.return_value.render.call_args_list
        self.assertEqual(len(views[2 * (first_retired_tick - 1)].args[3]), 1)
        self.assertEqual(views[2 * first_retired_tick].args[3], [])
        opponent = next(row for row in result["classification"] if row["car"] == 1)
        self.assertEqual(opponent["retired_reason"], "stalled")
        self.assertIsNone(opponent["race_time_s"])


if __name__ == "__main__":
    unittest.main()


class PitLaneTest(unittest.TestCase):
    def test_server_drives_the_stop_like_the_practice_telemetry(self):
        import types

        from inertia.racesim.pit import PHASES, pit_lane
        from inertia.racesim.race import Car, _pit_lane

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
        self.assertAlmostEqual(pit_lane(track).lateral_m, -2.77, delta=0.05)
        self.assertAlmostEqual(track.geometry.project(agent.state[0], agent.state[1]).lateral_m, 0.0, delta=0.05)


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
    TRACK_LENGTH = 100.0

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
        _contacts(cars, agents, RaceConfig(), 6.0, self.TRACK_LENGTH)
        return cars, agents

    def test_overlap_from_a_wall_reset_is_not_a_contact(self):
        from inertia.racesim.race import RaceConfig, _contacts

        cars, agents = self._pair(3.0, 3.0)
        cars[1].last_wall_hit = 6.0
        _contacts(cars, agents, RaceConfig(), 6.0, self.TRACK_LENGTH)
        self.assertEqual([(c.contact_strikes, c.penalty_s) for c in cars], [(0, 0.0), (0, 0.0)])
        self.assertFalse(any(car.contacts for car in cars))
        cars, agents = self._pair(3.0, 1.0)
        cars[1].last_wall_hit = 6.0
        _contacts(cars, agents, RaceConfig(), 6.1, self.TRACK_LENGTH)  # a later hit still counts
        self.assertEqual([c.contact_strikes for c in cars], [1, 0])

    def test_touching_cars_keep_their_motion(self):
        cars, agents = self._hit(3.0, 3.0)
        self.assertEqual((agents[0].state[0], agents[1].state[0]), (0.0, 0.55))  # as on the server: no push
        self.assertEqual((agents[0].state[3], agents[1].state[3]), (3.0, 3.0))
        self.assertEqual([c.damage for c in cars], [0.0, 0.0])  # same speed: no impact
        self.assertEqual([c.contact_strikes for c in cars], [1, 0])

    def test_one_incident_while_cars_overlap(self):
        from inertia.racesim.race import RaceConfig, _contacts

        cars, agents = self._hit(5.0, 2.0)
        damage = cars[0].damage
        _contacts(cars, agents, RaceConfig(), 6.01, self.TRACK_LENGTH)
        self.assertEqual((len(cars[0].contacts), cars[0].damage), (1, damage))
        agents[1].state[0] = 2.0  # apart again, then a new hit
        _contacts(cars, agents, RaceConfig(), 6.02, self.TRACK_LENGTH)
        agents[1].state[0] = 0.55
        _contacts(cars, agents, RaceConfig(), 6.03, self.TRACK_LENGTH)
        self.assertEqual(len(cars[0].contacts), 2)

    def test_cars_apart_do_not_touch(self):
        cars, agents = self._hit(5.0, 1.0, gap_m=0.7)
        self.assertEqual(agents[0].state[3], 5.0)
        self.assertEqual([c.strikes for c in cars], [0, 0])

    def test_rear_end_damages_both_cars_without_changing_speed(self):
        cars, agents = self._hit(5.0, 2.0)
        self.assertEqual((agents[0].state[3], agents[1].state[3]), (5.0, 2.0))
        self.assertAlmostEqual(cars[0].damage, 0.000213 * 3.0)
        self.assertEqual(cars[0].damage, cars[1].damage)
        self.assertEqual([(c.contact_strikes, c.penalty_s) for c in cars], [(1, 5.0), (0, 0.0)])
        self.assertEqual([c.contacts[0]["at_fault"] for c in cars], [True, False])
        self.assertEqual([c.contacts[0]["penalty_s"] for c in cars], [5.0, 0.0])

    def test_damage_scales_with_impact_speed(self):
        from inertia.racesim.race import RaceConfig, _contacts

        slow_cars, _ = self._hit(3.0, 2.0)
        fast_cars, _ = self._hit(6.0, 2.0)
        self.assertGreater(fast_cars[0].damage, slow_cars[0].damage)

        cars, agents = self._pair(6.0, 0.0)
        cars[0].damage = 0.9999
        _contacts(cars, agents, RaceConfig(), 6.0, self.TRACK_LENGTH)
        self.assertEqual(cars[0].retired, "damage")

    def test_retired_car_is_not_an_obstacle(self):
        cars, agents = self._hit(5.0, 0.0, front_retired=True)
        self.assertEqual(agents[1].state[0], 0.55)
        self.assertEqual(agents[1].state[3], 0.0)
        self.assertEqual(agents[0].state[3], 5.0)
        self.assertEqual(agents[0].state[0], 0.0)
        self.assertEqual((cars[0].contact_strikes, cars[0].damage), (0, 0.0))
        self.assertEqual((cars[1].strikes, cars[1].damage), (0, 0.0))

    def test_car_retired_by_an_impact_is_parked(self):
        cars, agents = self._pair(6.0, 0.0)
        cars[0].damage = 0.9995
        from inertia.racesim.race import RaceConfig, _contacts

        _contacts(cars, agents, RaceConfig(keep_retired=True), 6.0, self.TRACK_LENGTH)
        self.assertEqual(cars[0].retired, "damage")
        self.assertEqual(agents[0].state[3], 0.0)

    def test_cleared_car_is_not_hit(self):
        cars, agents = self._pair(5.0, 0.0, front_retired=True)
        cars[1].cleared = True
        from inertia.racesim.race import RaceConfig, _contacts

        _contacts(cars, agents, RaceConfig(), 6.0, self.TRACK_LENGTH)
        self.assertEqual((agents[0].state[3], cars[0].strikes), (5.0, 0))

    def test_car_cleared_by_an_impact_hits_nothing_else(self):
        import types

        import numpy as np

        from inertia.racesim.race import Car, RaceConfig, _contacts

        cars, agents = self._pair(6.0, 0.0)
        cars[0].damage = 0.9995
        cars.append(Car(2, (0, 255, 0), "medium"))
        state = np.zeros(7)
        state[0] = -0.55
        agents.append(types.SimpleNamespace(state=state, params=self.PARAMS))
        _contacts(cars, agents, RaceConfig(), 6.0, self.TRACK_LENGTH)
        self.assertTrue(cars[0].cleared)
        self.assertEqual(cars[2].strikes, 0)
        self.assertEqual(cars[2].damage, 0.0)

    def test_repeat_window_is_unordered_and_starts_at_last_counted_contact(self):
        from inertia.racesim.race import RaceConfig, _contacts

        cars, agents = self._pair(3.0, 2.0)
        config = RaceConfig()
        for now, count, reason in (
            (6.0, 1, "at_fault_contact"),
            (9.0, 1, "repeat_contact"),
            (11.0, 1, "repeat_contact"),
            (11.01, 2, "at_fault_contact"),
            (17.0, 3, "at_fault_contact"),
        ):
            for car in cars:
                car.touching.clear()  # a new incident each time
            agents[0].state[0], agents[1].state[0] = 0.0, 0.55
            agents[0].state[3], agents[1].state[3] = 3.0, 2.0
            _contacts(cars[::-1] if now == 9.0 else cars, agents, config, now, self.TRACK_LENGTH)
            self.assertEqual(cars[0].contact_strikes, count)
            self.assertEqual(cars[0].contacts[-1]["reason"], reason)
        self.assertEqual((cars[0].strikes, cars[0].penalty_s, cars[0].retired), (0, 15.0, "black_flag"))
        self.assertEqual((cars[1].contact_strikes, cars[1].penalty_s, cars[1].retired), (0, 0.0, None))

    def test_hard_hits_retire_on_damage(self):
        from inertia.racesim.race import RaceConfig, _contacts

        cars, agents = self._pair(6.0, 0.0)
        cars[0].damage = 0.9995
        _contacts(cars, agents, RaceConfig(), 6.0, self.TRACK_LENGTH)
        self.assertEqual(cars[0].retired, "damage")

    def test_side_impact_is_judged_without_a_push(self):
        import math

        from inertia.racesim.race import RaceConfig, _contacts

        cars, agents = self._pair(4.0, 2.0, gap_m=0.0)
        agents[0].state[1], agents[0].state[4] = -0.3, math.pi / 2  # car 0 drives into car 1's side
        cars[0].travelled = self.TRACK_LENGTH
        _contacts(cars, agents, RaceConfig(), 6.0, self.TRACK_LENGTH)
        self.assertEqual((agents[0].state[1], agents[1].state[1], agents[0].state[3]), (-0.3, 0.0, 4.0))
        self.assertGreater(cars[1].damage, 0.0)
        self.assertEqual([(c.contact_strikes, c.penalty_s) for c in cars], [(1, 5.0), (0, 0.0)])
        self.assertEqual(cars[0].lap(self.TRACK_LENGTH), 2)
        self.assertEqual(cars[0].travelled, self.TRACK_LENGTH)

    def test_opening_grace_ends_at_five_seconds(self):
        from inertia.racesim.race import _contacts

        cars, agents = self._pair(3.0, 2.0)
        _contacts(cars, agents, RaceConfig(), 4.99, self.TRACK_LENGTH)
        self.assertEqual([c.contacts[-1]["reason"] for c in cars], ["lap1_grace", "lap1_grace"])
        self.assertEqual([c.contact_strikes for c in cars], [0, 0])
        cars, agents = self._pair(3.0, 2.0)
        _contacts(cars, agents, RaceConfig(), 5.0, self.TRACK_LENGTH)
        self.assertEqual([c.contact_strikes for c in cars], [1, 0])

    def test_hitting_a_stopped_car_is_no_fault_but_still_has_an_impact(self):
        cars, agents = self._hit(5.0, 0.24)
        self.assertEqual([c.contacts[-1]["reason"] for c in cars], ["stopped_car", "stopped_car"])
        self.assertEqual([(c.contact_strikes, c.penalty_s) for c in cars], [(0, 0.0), (0, 0.0)])
        self.assertGreater(cars[1].damage, 0.0)

    def test_nearly_equal_side_contact_blames_trailing_car_across_start_line(self):
        from inertia.racesim.race import _contacts

        cars, agents = self._pair(3.0, 3.0, gap_m=0.1)
        cars[0].travelled, cars[1].travelled = self.TRACK_LENGTH - 0.2, 0.1
        agents[0].state[1] = -0.3
        _contacts(cars, agents, RaceConfig(), 6.0, self.TRACK_LENGTH)
        self.assertEqual([c.contact_strikes for c in cars], [1, 0])

    def test_dead_even_side_contact_is_a_racing_incident(self):
        from inertia.racesim.race import _contacts

        cars, agents = self._pair(3.0, 3.0, gap_m=0.0)
        agents[0].state[1] = -0.3
        _contacts(cars, agents, RaceConfig(), 6.0, self.TRACK_LENGTH)
        self.assertEqual([c.contacts[-1]["reason"] for c in cars], ["racing_incident", "racing_incident"])
        self.assertEqual([c.contact_strikes for c in cars], [0, 0])
