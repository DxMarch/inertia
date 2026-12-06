import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from inertia.racesim.pit import pit_lane
from inertia.racesim.race import (
    Action,
    Car,
    RaceConfig,
    _advance,
    _contacts,
    _QualifyingLaps,
    _results,
    _retire,
    run_race,
)
from inertia.racesim.track import RaceTrack


class SportingRulesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.track = RaceTrack.load("Spielberg")

    def move(self, car, station, outside, now, config):
        agent = SimpleNamespace(state=np.zeros(7), params={}, in_collision=False)
        pose = self.track.geometry.point_at(station)
        with patch("inertia.racesim.race.wheel_track_excesses", return_value=(float(outside), -1.0)):
            _advance(car, np.asarray(pose), agent, self.track, config, now)

    def statuses(self, car, config, laps, request):
        length = self.track.length_m
        seen = []
        for i in range(1, 128 * laps):
            car.pit_requested = request(car)
            self.move(car, length * (i % 128) / 128 + 0.01, False, float(i), config)
            seen.append((car.travelled, car.pit_status))
        return seen

    def test_stop_only_starts_inside_the_pit_window(self):
        config = RaceConfig(laps=10, pit_window=(2, 2))
        length = self.track.length_m
        late = Car(0, (0, 0, 0), "medium")
        seen = self.statuses(late, config, 4, lambda car: car.travelled > 2 * length)
        self.assertEqual({status for _, status in seen}, {"not_required"})
        early = Car(0, (0, 0, 0), "medium")
        seen = self.statuses(early, config, 3, lambda car: True)
        started = [travelled for travelled, status in seen if status == "approach"]
        self.assertEqual(int(started[0] // length), 1)  # on lap 2, at the approach station
        self.assertAlmostEqual(started[0] % length, pit_lane(self.track).approach_s, delta=3.0)
        self.assertEqual(seen[-1][1], "entering")  # then the server takes over

    def test_wall_hit_keeps_heading_and_counts_once_per_incident(self):
        from inertia.racesim.race import _keep_heading_on_wall_hits

        def zeroing_check(scan):
            agent.state[3:] = 0.0  # what f1tenth does on a wall hit
            return True

        agent = SimpleNamespace(state=np.array([1.0, 2.0, 0.1, 3.0, 3.4, 0.5, 0.0]), check_ttc=zeroing_check)
        _keep_heading_on_wall_hits(SimpleNamespace(unwrapped=SimpleNamespace(sim=SimpleNamespace(agents=[agent]))))
        self.assertTrue(agent.check_ttc(None))
        self.assertEqual((agent.state[3], agent.state[4]), (0.0, 3.4))
        config, car = RaceConfig(), Car(0, (0, 0, 0), "medium")
        for now in (1.0, 1.2, 1.5, 3.0):
            wall = SimpleNamespace(state=np.zeros(7), params={}, in_collision=True)
            with patch("inertia.racesim.race.wheel_track_excesses", return_value=(-1.0, -1.0)):
                _advance(car, np.asarray(self.track.geometry.point_at(1.0)), wall, self.track, config, now)
        self.assertEqual(car.contact_strikes, 2)

    def test_gp1_penalties_two_contacts_and_three_track_limits_disqualify(self):
        config = RaceConfig()
        car, other = Car(0, (0, 0, 0), "medium"), Car(1, (0, 0, 0), "medium")
        params = {"length": 0.58, "width": 0.31}
        for now in (1.0, 5.0):  # two separate touches, more than CONTACT_GAP_S apart
            agents = [SimpleNamespace(state=np.zeros(7), params=params) for _ in range(2)]
            agents[1].state[0] = 0.3
            _contacts([car, other], agents, config, now)
        self.assertEqual((car.contact_strikes, car.penalty_s), (2, 10.0))
        for i, outside in enumerate((True, False, True, False), 10):
            self.move(car, i, outside, float(i), config)
        self.assertEqual((car.strikes, car.penalty_s, car.retired), (4, 10.0, None))
        self.move(car, 15, True, 15.0, config)  # third track-limit breach: +5 s and the fifth strike
        self.assertEqual((car.strikes, car.penalty_s, car.retired), (5, 15.0, "black_flag"))

    def test_off_track_invalidates_current_lap_but_not_next_clean_lap(self):
        car = Car(0, (0, 0, 0), "medium", qualifying=_QualifyingLaps())
        config = RaceConfig(max_strikes=1)
        length = self.track.length_m
        for i in range(1, 257):
            self.move(car, length * i / 128 + 0.01, i in (1, 2), float(i), config)
        self.assertEqual(car.qualifying.laps, [{"time_s": 128.0, "valid": False}, {"time_s": 128.0, "valid": True}])
        self.assertEqual(car.qualifying.best_time, 128.0)
        self.assertEqual(car.strikes, 1)
        self.assertEqual(car.penalty_s, 0)
        self.assertIsNone(car.retired)

    def test_penalty_for_three_excursions_changes_classification(self):
        car = Car(0, (0, 0, 0), "medium")
        other = Car(1, (0, 0, 0), "medium")
        config = RaceConfig()
        for i, outside in enumerate((True, True, False, True, False, True), 1):
            self.move(car, i, outside, float(i), config)
        self.assertEqual((car.strikes, car.penalty_s), (3, 5.0))
        self.assertIsNone(car.retired)
        car.finished_at, other.finished_at = 30.0, 33.0
        result = _results([car, other], 0, self.track.length_m, config, 33.0)
        self.assertEqual(result["position"], 2)
        self.assertEqual(result["race_time_s"], 30.0)
        self.assertEqual(result["adjusted_race_time_s"], 35.0)

    def test_mixed_fifth_strike_black_flags_even_when_other_car_is_retired(self):
        for keep_retired in (False, True):
            with self.subTest(keep_retired=keep_retired):
                config = RaceConfig(keep_retired=keep_retired)
                car = Car(0, (0, 0, 0), "medium")
                other = Car(1, (0, 0, 0), "medium")
                for i in range(1, 9):
                    self.move(car, i, i % 2 == 1, float(i), config)
                _retire(other, "deadline", config)
                agents = [SimpleNamespace(state=np.zeros(7), params={"length": 0.58, "width": 0.31}) for _ in range(2)]
                _contacts([car, other], agents, config, 10.0)
                self.assertEqual(car.strikes, 4 + keep_retired)
                self.assertEqual(car.contact_strikes, int(keep_retired))
                self.assertEqual(car.retired, "black_flag" if keep_retired else None)
                self.assertEqual(other.strikes, 0)

    @patch("inertia.racesim.race.RaceCamera")
    @patch("inertia.racesim.race.time")
    def test_qualifying_deadline_is_independent_and_driver_sees_solo_phase(self, clock, camera):
        def running_clock():
            yield 0.0
            yield 0.101
            while True:
                yield 1.0

        clock.perf_counter = Mock(side_effect=running_clock())
        camera.return_value.render.return_value = np.zeros((240, 320, 3), dtype=np.uint8)
        driver = Mock(return_value=Action(0.0, 1.0, pit_request=True), spec=lambda obs: None)
        config = RaceConfig(opponents=0, qualifying_laps=1, cutoff_s=0.06)
        result = run_race(driver, config)
        quali = result["qualifying"][0]
        self.assertEqual(quali["retired"], "deadline")
        self.assertEqual(quali["missed_deadlines"], 1)
        self.assertIsNone(result["retired"])
        qualifying_obs, race_obs, *_ = [call.args[0] for call in driver.call_args_list]
        self.assertEqual(qualifying_obs.phase, "qualifying")
        self.assertFalse(qualifying_obs.situation.pit_window_open)
        self.assertFalse(any(reading.valid for reading in qualifying_obs.opponents))
        self.assertEqual(race_obs.phase, "race")

    @patch("inertia.racesim.race._advance")
    @patch("inertia.racesim.race.RaceCamera")
    def test_best_valid_time_sets_real_grid_slots(self, camera, advance):
        camera.return_value.render.return_value = np.zeros((240, 320, 3), dtype=np.uint8)

        def finish_laps(car, pose, agent, track, config, now):
            if car.qualifying is None:
                return
            speed = car.control[1]
            split = 0.01 if speed == 1.0 else 0.02
            if now >= (len(car.qualifying.laps) + 1) * split:
                car.travelled = (len(car.qualifying.laps) + 1) * track.length_m
                car.qualifying.advance(car.travelled, track.length_m, speed == 1.0, now)

        advance.side_effect = finish_laps
        ego = Mock(return_value=Action(0.0, 2.0), spec=lambda obs: None)
        config = RaceConfig(opponents=1, grid_slot=1, qualifying_laps=2, cutoff_s=0.06)
        result = run_race(ego, config, opponent_factory=lambda: lambda obs: Action(0.0, 1.0))
        self.assertEqual([row["best_lap_s"] for row in result["qualifying"]], [0.02, None])
        self.assertEqual([row["you"] for row in result["qualifying"]], [True, False])
        self.assertEqual([call.args[0].tick for call in ego.call_args_list if call.args[0].phase == "qualifying"], [0])
        self.assertEqual(ego.call_args_list[-1].args[0].situation.position, 1)
        self.assertTrue(result["classification"][0]["you"])
