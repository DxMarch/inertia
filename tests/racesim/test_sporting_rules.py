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
    _apply,
    _QualifyingLaps,
    _results,
    race_info,
    run_race,
)
from inertia.racesim.track import RaceTrack
from inertia.strategy.tyre_strategy import choose_starting_tyre


class SportingRulesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.track = RaceTrack.load("Spielberg")

    def move(self, car, station, outside, now, config, wall=False):
        agent = SimpleNamespace(state=np.zeros(7), params={}, in_collision=wall)
        pose = self.track.geometry.point_at(station)
        with patch("inertia.racesim.race.wheel_track_excesses", return_value=(float(outside), -1.0)):
            _advance(car, np.asarray(pose), agent, self.track, config, now)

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

    def test_qualifying_tyre_choice_has_no_race_pit_window(self):
        early = RaceConfig(laps=2, pit_window=(1, 1), track_degradation=0.5)
        late = RaceConfig(laps=2, pit_window=(9, 9), track_degradation=0.5)
        early_info = race_info(early, self.track, qualifying=True)
        late_info = race_info(late, self.track, qualifying=True)
        self.assertEqual(early_info, late_info)
        self.assertNotIn("pit_window_start_lap", early_info)
        self.assertNotIn("pit_window_end_lap", early_info)
        self.assertFalse(early_info["mandatory_pit"])
        with patch("inertia.strategy.tyre_strategy._stint_score", return_value=1.0) as stint_score:
            choose_starting_tyre(early_info)
        self.assertEqual([call.args[1] for call in stint_score.call_args_list], [2, 2, 2])

    def test_penalty_for_three_excursions_changes_classification(self):
        car = Car(0, (0, 0, 0), "medium")
        config = RaceConfig()
        for i, outside in enumerate((True, True, False, True, False, True), 1):
            self.move(car, i, outside, float(i), config)
        self.assertEqual((car.strikes, car.penalty_s), (3, 5.0))
        self.assertIsNone(car.retired)
        car.finished_at = 30.0
        result = _results(car, self.track.length_m, config, 33.0)
        self.assertEqual(result["race_time_s"], 30.0)
        self.assertEqual(result["adjusted_race_time_s"], 35.0)
        self.assertEqual(
            result["penalties"], [{"tick": 120, "time_s": 6.0, "reason": "track_limits", "penalty_s": 5.0}]
        )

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
            self.move(car, 1.0, False, now, config, wall=True)
        self.assertEqual(car.wall_strikes, 2)
        self.assertLess(abs(car.lateral), self.track.geometry.width_at(1.0)[0])

    def test_wall_hit_is_the_fifth_strike(self):
        config = RaceConfig()
        car = Car(0, (0, 0, 0), "medium")
        for i in range(1, 9):
            self.move(car, i, i % 2 == 1, float(i), config)
        self.assertEqual((car.strikes, car.retired), (4, None))
        self.move(car, 9, False, 9.0, config, wall=True)
        self.assertEqual((car.strikes, car.wall_strikes, car.retired), (5, 1, "black_flag"))
        result = _results(car, self.track.length_m, config, 9.0)
        self.assertEqual((result["track_limit_strikes"], result["wall_strikes"]), (4, 1))

    def test_third_isolated_late_reply_retires_without_applying_late_actions(self):
        config = RaceConfig(deadline_ms=50.0)
        car = Car(0, (0, 0, 0), "medium")
        on_time = Action(0.1, 2.0)
        late = Action(0.2, 3.0, pit_request=True, pit_compound="hard")
        for tick in range(6):
            missed = tick % 2 == 1
            car.latencies.append(51.0 if missed else 50.0)
            _apply(car, late if missed else on_time, config, tick, tick / 20.0)
            self.assertEqual(car.consecutive_late_replies, int(missed))
            self.assertFalse(car.pit_requested)
            self.assertIsNone(car.pit_compound)
            if tick < 5:
                self.assertIsNone(car.retired)
                self.assertEqual(car.control, (0.1, 2.0))

        result = _results(car, self.track.length_m, config, 0.25)
        self.assertEqual((result["retired"], result["retired_reason"]), ("timeout", "timeout"))
        self.assertEqual((result["late_replies"], result["missed_deadlines"]), (3, 3))
        self.assertEqual(
            result["late_reply_events"],
            [{"tick": tick, "time_s": tick / 20.0, "elapsed_ms": 51.0, "limit_ms": 50.0} for tick in (1, 3, 5)],
        )

    def test_two_consecutive_late_replies_retire(self):
        config = RaceConfig(deadline_ms=50.0)
        car = Car(0, (0, 0, 0), "medium")
        for tick in range(2):
            car.latencies.append(51.0)
            _apply(car, Action(0.0, 0.0), config, tick, tick / 20.0)
            self.assertEqual(car.retired, None if tick == 0 else "timeout")
        self.assertEqual((car.late_replies, car.consecutive_late_replies), (2, 2))

    @patch("inertia.racesim.race.RaceCamera")
    def test_stationary_car_retires_at_twenty_seconds_as_dnf(self, camera):
        camera.return_value.render.return_value = np.zeros((240, 320, 3), dtype=np.uint8)
        result = run_race(lambda obs: Action(0.0, 0.0), RaceConfig(cutoff_s=20.5))
        self.assertEqual(result["retired_reason"], "stalled")
        self.assertEqual(result["sim_time_s"], 20.0)
        self.assertFalse(result["finished"])
        self.assertFalse(result["scores"])
        self.assertEqual(result["strikes"], 0)

    @patch("inertia.racesim.race.RaceCamera")
    def test_speed_above_threshold_resets_stall_timer(self, camera):
        camera.return_value.render.return_value = np.zeros((240, 320, 3), dtype=np.uint8)

        def move_once(car, pose, agent, track, config, now):
            _advance(car, pose, agent, track, config, now)
            agent.state[3] = 0.3 if now == 0.08 else 0.0

        with patch("inertia.racesim.race._advance", side_effect=move_once):
            result = run_race(lambda obs: Action(0.0, 0.0), RaceConfig(stall_timeout_s=0.1, cutoff_s=0.25))
        self.assertEqual(result["retired_reason"], "stalled")
        self.assertEqual(result["sim_time_s"], 0.18)

    @patch("inertia.racesim.race.RaceCamera")
    def test_serving_a_pit_stop_resets_stall_timer(self, camera):
        camera.return_value.render.return_value = np.zeros((240, 320, 3), dtype=np.uint8)

        def serve_then_leave(tick, car, pose):
            if tick == 1:
                car.pit_status = "serving"
                car.serve_until = 1.0
            elif tick == 5:
                car.pit_status = "complete"

        result = run_race(
            lambda obs: Action(0.0, 0.0),
            RaceConfig(stall_timeout_s=0.1, cutoff_s=0.4),
            on_tick=serve_then_leave,
        )
        self.assertEqual(result["retired_reason"], "stalled")
        self.assertEqual(result["sim_time_s"], 0.35)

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
        config = RaceConfig(qualifying_laps=1, cutoff_s=0.06)
        result = run_race(driver, config)
        quali = result["qualifying"]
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
    def test_best_valid_lap_is_reported(self, camera, advance):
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
        config = RaceConfig(qualifying_laps=2, cutoff_s=0.06)
        result = run_race(ego, config)
        self.assertEqual(result["qualifying"]["best_lap_s"], 0.02)
        self.assertEqual([lap["valid"] for lap in result["qualifying"]["laps"]], [True, True])
