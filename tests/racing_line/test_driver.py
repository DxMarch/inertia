import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from simulation.grand_prix.policy import Action, Observation, OpponentReading, RaceSituation

from inertia.racing_line.driver import Driver, _traffic_cap
from inertia.racing_line.edges import Corridor, measure
from inertia.racing_line.track import build_track
from tests.racing_line.test_track import circle


class RacingLineTest(unittest.TestCase):
    def test_falls_back_when_lookahead_leaves_measured_edges(self):
        driver = Driver()
        track = build_track(*circle())
        assert track is not None
        driver.track = track
        road = Corridor(np.array([-1.1, 0.0, 0.0]), np.array([1.1, 0.0, 0.0]), 1.0, 3.5)
        camera = Action(0.0, 7.0)
        self.assertIsNotNone(driver._follow(road, 0.0, 0.0, 1 / 12, 4.0, 1.0, camera))
        track.observed[(track.indices(np.array(2.25)) + 1) % len(track.line)] = False
        self.assertIsNone(driver._follow(road, 0.0, 0.0, 1 / 12, 4.0, 1.0, camera))

    def test_brakes_using_the_same_station_match_as_steering(self):
        driver = Driver()
        track = build_track(*circle())
        assert track is not None
        curvature = np.zeros_like(track.curvature)
        curvature[track.indices(np.array(4.25))] = 0.19
        limits = np.full_like(track.speed_squared, 49.0)
        limits[track.indices(np.array(2.5))] = 4.0
        driver.track = replace(track, curvature=curvature, speed_squared=limits)
        road = Corridor(np.array([-1.1, 0.0, 0.0]), np.array([1.1, 0.0, 0.0]), 1.0, 3.5)
        target = driver._follow(road, 0.0, 0.0, 0.19, 4.0, 1.0, Action(0.0, 7.0))
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target[1], 2.0)

    def test_grid_rollout_is_not_part_of_the_periodic_lap(self):
        driver = Driver()
        driver._station = 103.0
        driver._samples = [(2.0, 0.1, 1.8), (4.0, 0.2, 2.0), (104.0, 0.2, 2.0)]
        driver._odometry = [(2.0, 0.1), (8.0, 0.2)]
        with patch("inertia.racing_line.driver.build_track") as build:
            driver._finish_map(100)
        build.assert_called_once_with(100.0, [(1.0, 0.2, 2.0), (101.0, 0.2, 2.0)], [(5.0, 0.2)])

    def test_brakes_for_car_on_steered_path_before_it_is_directly_ahead(self):
        car = OpponentReading(valid=True, longitudinal_m=4.0, lateral_m=1.6, closing_speed_mps=5.0)
        obs = Observation(np.zeros((120, 160, 3), dtype=np.uint8), 6.5, 0, "race", opponents=(car,))
        self.assertLess(_traffic_cap(obs, 0.066, 6.5), 5.0)
        self.assertEqual(_traffic_cap(obs, -0.066, 6.5), float("inf"))

    def test_measures_two_edges_and_rejects_clipped_road(self):
        height, width = 120, 160
        frame = np.full((height, width, 3), (20, 110, 40), dtype=np.uint8)
        focal = width / (2 * np.tan(np.deg2rad(50)))
        px, py = np.meshgrid(np.arange(width) + 0.5 - width / 2, np.arange(height) + 0.5 - height / 2)
        pitch = np.deg2rad(8)
        depth = 0.2 / np.maximum(np.sin(pitch) + py / focal * np.cos(pitch), 1e-6)
        lateral = -px / focal * depth
        frame[(lateral >= -1.0) & (lateral <= 1.1)] = 90
        road = measure(frame)
        self.assertIsNotNone(road)
        assert road is not None
        np.testing.assert_allclose(road.bounds(np.array(2.25)), (-1.0, 1.1), atol=0.08)
        self.assertIsNone(measure(np.full_like(frame, 90)))

    def test_activates_after_mapping_and_falls_back_for_traffic_and_pits(self):
        driver = Driver()
        driver.load(None)
        length, samples = circle()
        driver._station = length
        driver._samples = samples
        driver._session = ("race", 100, 1)
        driver._started_from_grid = True
        road = Corridor(np.array([-1.1, 0.0, 0.042]), np.array([1.1, 0.0, 0.042]), 1.0, 3.5)
        situation = RaceSituation(1, 2, 3, None, None, 0.9, True, "complete", False, True)
        obs = Observation(np.zeros((120, 160, 3), dtype=np.uint8), 4.0, 101, "race", situation=situation)
        camera = Action(0.027, 7.0)
        with (
            patch.object(driver.camera, "drive", return_value=camera) as live,
            patch("inertia.racing_line.driver.measure", return_value=road),
        ):
            mapped = driver.drive(obs)
            self.assertIsNotNone(driver.track)
            self.assertEqual(driver.line_ticks, 1)
            self.assertNotEqual(mapped.steering_rad, camera.steering_rad)
            self.assertLessEqual(mapped.target_speed_mps, camera.target_speed_mps)
            alongside = OpponentReading(valid=True, longitudinal_m=0.0, lateral_m=0.8)
            self.assertEqual(driver.drive(replace(obs, tick=102, opponents=(alongside,))), camera)
            pit = Action(0.027, 7.0, True, "hard")
            live.return_value = pit
            self.assertEqual(driver.drive(replace(obs, tick=103)), pit)
            self.assertEqual(driver.line_ticks, 1)
