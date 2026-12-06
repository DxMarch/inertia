import unittest

import numpy as np
from simulation.grand_prix.policy import Observation, OpponentReading

from inertia.strategy.traffic import TrafficLayer


def observation(*cars: OpponentReading, speed: float = 5.0, tick: int = 10) -> Observation:
    return Observation(np.zeros((240, 320, 3), np.uint8), speed, tick, "race", opponents=cars)


def car(lon: float, lat: float = 0.0, closing: float = 0.0) -> OpponentReading:
    return OpponentReading(
        valid=True,
        range_m=float(np.hypot(lon, lat)),
        longitudinal_m=lon,
        lateral_m=lat,
        closing_speed_mps=closing,
        length_m=0.58,
        width_m=0.31,
    )


class TrafficLayerTest(unittest.TestCase):
    def test_free_road_changes_nothing(self):
        layer = TrafficLayer({})
        self.assertEqual(layer.apply(0.1, 6.0, observation()), (0.1, 6.0))
        self.assertEqual(layer.apply(0.1, 6.0, observation(car(-3.0))), (0.1, 6.0))  # behind us
        self.assertEqual(layer.apply(0.1, 6.0, observation(car(4.0, lat=2.0))), (0.1, 6.0))  # beside our path

    def test_slows_behind_a_closer_car(self):
        layer = TrafficLayer({})
        _, far = layer.apply(0.0, 6.0, observation(car(3.0, closing=2.0)))
        _, near = TrafficLayer({}).apply(0.0, 6.0, observation(car(1.5, closing=2.0)))
        self.assertLess(far, 6.0)
        self.assertLess(near, far)
        self.assertGreaterEqual(near, 0.3)  # traffic_min_speed

    def test_can_be_switched_off(self):
        layer = TrafficLayer({"traffic": False})
        self.assertEqual(layer.apply(0.0, 6.0, observation(car(1.5, closing=2.0))), (0.0, 6.0))

    def test_overtake_bias_steers_away_from_the_car(self):
        layer = TrafficLayer({"overtake_bias": 0.05})
        steer, _ = layer.apply(0.0, 6.0, observation(car(2.0, lat=0.1, closing=2.0)))
        self.assertLess(steer, 0.0)  # car slightly left: steer right


if __name__ == "__main__":
    unittest.main()
