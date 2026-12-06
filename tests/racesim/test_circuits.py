import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from inertia.racesim import circuits
from inertia.racesim.pit import _straight_approach, pit_lane
from inertia.racesim.race import _sl
from inertia.racesim.track import RaceTrack


class AddedCircuitTest(unittest.TestCase):
    def test_survey_becomes_a_loadable_circuit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(circuits, "CIRCUITS_DIR", Path(tmp)):
            angles = np.linspace(0, 2 * math.pi, 200, endpoint=False)
            survey = Path(tmp) / "Oval.csv"
            np.savetxt(
                survey,
                np.column_stack((600 * np.cos(angles), 300 * np.sin(angles), *np.full((2, 200), 6.0))),
                delimiter=",",
            )
            circuits.add_circuit(survey)
            self.assertIn("Oval", circuits.circuit_names())
            track = RaceTrack.load("oval")
            self.assertEqual(track.name, "Oval")
            self.assertAlmostEqual(track.length_m, 0.08 * 2 * math.pi * math.sqrt((600**2 + 300**2) / 2), delta=8)
            self.assertAlmostEqual(float(sum(track.geometry.width_at(0.0))), 2 * 6.0 * 0.155, delta=0.05)

    def test_crossover_wheels_project_onto_their_own_section(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(circuits, "CIRCUITS_DIR", Path(tmp)):
            t = np.linspace(0, 2 * math.pi, 400, endpoint=False)
            survey = Path(tmp) / "Eight.csv"  # a figure of eight that crosses itself at the origin
            xy = 600 * np.column_stack((np.sin(t), np.sin(t) * np.cos(t)))
            np.savetxt(survey, np.column_stack((xy, *np.full((2, 400), 6.0))), delimiter=",")
            circuits.add_circuit(survey)
            g = RaceTrack.load("Eight").geometry
            bx, by, _ = g.point_at(g.length_m / 2, 0.0)  # the other pass through the crossing
            ax, ay, _ = g.point_at(g.length_m / 2 + 1.0, 0.0)
            along = np.array([ax - bx, ay - by]) / math.hypot(ax - bx, ay - by)
            x, y = np.array([bx, by]) + along  # 1 m along the other section: road, but off ours
            self.assertAlmostEqual(_sl(g, x, y, g.project(x, y).segment_index)[1], 0.0, delta=0.05)
            self.assertGreater(abs(_sl(g, x, y, 0)[1]), g.width_at(0.0)[1])
            eight = RaceTrack.load("Eight")
            lane = pit_lane(eight)  # placed by the measured stops' pattern, not by name
            self.assertAlmostEqual(lane.approach_s, _straight_approach(eight, lane.length_m))

    def test_bundled_names_cannot_be_overwritten(self) -> None:
        with self.assertRaises(ValueError):
            circuits.add_circuit(Path("Spa.csv"))


class BundledTumCircuitsTest(unittest.TestCase):
    def test_every_added_circuit_has_its_files(self) -> None:
        names = circuits.added_circuits()
        self.assertGreaterEqual(len(names), 21)
        for name in names:
            for suffix in (".yaml", ".png", "_centerline.csv", "_runoff.json"):
                self.assertTrue((circuits.CIRCUITS_DIR / name / f"{name}{suffix}").is_file(), f"{name}{suffix}")

    def test_an_added_circuit_loads(self) -> None:
        self.assertEqual(RaceTrack.load("monza").name, "Monza")


if __name__ == "__main__":
    unittest.main()
