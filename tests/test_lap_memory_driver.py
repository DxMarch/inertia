import unittest
from collections import deque
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from simulation.grand_prix.policy import CarState, Observation, RaceSituation

from inertia.lap_memory_driver import Driver, LapProfile
from inertia.learned_driver import Driver as LearnedDriver
from inertia.training.policies import registry

_FRAME = np.zeros((120, 160, 3), dtype=np.uint8)
_SITUATION = RaceSituation(1, 1, 3, None, None, 1.0, False, "not_required", False, False)


def observation(tick, lap, *, strikes=0, pit_status="not_required", pit_requested=False):
    return Observation(
        _FRAME,
        5.0,
        tick,
        "race",
        situation=replace(_SITUATION, lap=lap, pit_status=pit_status, pit_requested=pit_requested),
        car_state=CarState(track_limit_strikes=strikes),
    )


class LapMemoryDriverTest(unittest.TestCase):
    def test_registers_alongside_learned_policy_with_shared_trainer(self):
        policies = registry(["inertia.training.learned_plugin", "inertia.training.lap_memory_plugin"])
        self.assertIsInstance(policies["lap-memory"].driver(), Driver)
        self.assertIs(policies["lap-memory"].train, policies["learned-perception"].train)

    def test_match_corrects_drift_but_rejects_flat_and_ambiguous_curves(self):
        profile = LapProfile([(float(i), 0.45 if 17 <= i <= 19 else 0.0) for i in range(60)], 60.0)
        stations = np.arange(8.0, 20.5, 0.5)
        self.assertEqual(profile.match(deque(zip(stations, profile.at(stations + 2), strict=True)), 0.0), 2.0)
        self.assertIsNone(profile.match(deque(zip(stations, np.zeros_like(stations), strict=True)), 0.0))
        repeated = LapProfile([(float(i), 0.5 * (i % 2)) for i in range(60)], 60.0)
        self.assertIsNone(repeated.match(deque(zip(stations, repeated.at(stations), strict=True)), 0.0))

    @patch("inertia.learned_driver.Perception")
    def test_learns_on_first_lap_only_and_brakes_before_stored_corner(self, model):
        memory, learned = Driver(), LearnedDriver()
        memory.load(Path("weights"))
        learned.load(Path("weights"))
        for tick in range(160):
            model.return_value.predict.return_value = (0.02, 1.0 if 4 <= tick <= 12 else 0.0)
            snapshot = observation(tick, 1)
            self.assertEqual(memory.drive(snapshot), learned.drive(snapshot))

        model.return_value.predict.return_value = (0.02, 0.0)
        lap_two = observation(160, 2)
        planned, live = memory.drive(lap_two), learned.drive(lap_two)
        self.assertEqual(planned.steering_rad, live.steering_rad)
        self.assertLess(planned.target_speed_mps, live.target_speed_mps)
        for tick in range(161, 201):
            planned = memory.drive(observation(tick, 2))
        self.assertGreater(planned.target_speed_mps, live.target_speed_mps)
        for tick in range(201, 280):
            planned = memory.drive(observation(tick, 2))
        self.assertEqual(planned, live)
        self.assertLess(memory.drive(observation(280, 3)).target_speed_mps, live.target_speed_mps)

    @patch("inertia.learned_driver.Perception")
    def test_records_and_uses_profile_while_mandatory_stop_is_pending(self, model):
        memory, learned = Driver(), LearnedDriver()
        memory.load(Path("weights"))
        learned.load(Path("weights"))
        model.return_value.predict.return_value = (0.0, 0.0)
        for tick in range(160):
            first_lap = observation(tick, 1, pit_status="pending")
            self.assertEqual(memory.drive(first_lap), learned.drive(first_lap))
        second_lap = observation(160, 2, pit_status="pending")
        self.assertGreater(memory.drive(second_lap).target_speed_mps, learned.drive(second_lap).target_speed_mps)

    @patch("inertia.learned_driver.Perception")
    def test_pitting_recovery_gap_and_reset_use_live_control(self, model):
        model.return_value.predict.return_value = (0.0, 0.0)
        for disrupted in (
            observation(161, 2, strikes=1),
            observation(161, 2, pit_status="serving"),
            observation(161, 2, pit_status="pending", pit_requested=True),
            observation(162, 2),
        ):
            with self.subTest(tick=disrupted.tick, situation=disrupted.situation):
                memory, learned = Driver(), LearnedDriver()
                memory.load(Path("weights"))
                learned.load(Path("weights"))
                for tick in range(160):
                    memory.drive(observation(tick, 1))
                self.assertGreater(
                    memory.drive(observation(160, 2)).target_speed_mps,
                    learned.drive(observation(160, 2)).target_speed_mps,
                )
                self.assertEqual(memory.drive(disrupted), learned.drive(disrupted))
                self.assertEqual(memory.drive(observation(0, 2)), learned.drive(observation(0, 2)))

    @patch("inertia.learned_driver.Perception")
    def test_defers_to_learned_edge_recovery(self, model):
        memory, learned = Driver(), LearnedDriver()
        memory.load(Path("weights"))
        learned.load(Path("weights"))
        model.return_value.predict.return_value = (0.0, 0.0)
        with patch("inertia.learned_driver._edge_recovery", return_value=(0.02, 5.5)):
            self.assertEqual(memory.drive(observation(0, 1)), learned.drive(observation(0, 1)))
        for tick in range(1, 160):
            memory.drive(observation(tick, 1))
        lap_two = observation(160, 2)
        self.assertGreater(memory.drive(lap_two).target_speed_mps, learned.drive(lap_two).target_speed_mps)
        with patch("inertia.learned_driver._edge_recovery", return_value=(0.02, 5.5)):
            recovering = observation(161, 2)
            self.assertEqual(memory.drive(recovering), learned.drive(recovering))

    @patch("inertia.learned_driver.Perception")
    def test_rejects_incomplete_first_lap_and_missing_lap_signal(self, model):
        model.return_value.predict.return_value = (0.0, 0.0)
        memory, learned = Driver(), LearnedDriver()
        memory.load(Path("weights"))
        learned.load(Path("weights"))
        memory.choose_starting_tyre({"track_length_m": 100.0})
        for tick in range(120):
            memory.drive(observation(tick, 1))
        snapshot = observation(120, 2)
        self.assertEqual(memory.drive(snapshot), learned.drive(snapshot))
        without_lap = replace(observation(121, 2), situation=None)
        self.assertEqual(memory.drive(without_lap), learned.drive(without_lap))
