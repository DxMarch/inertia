import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from inertia.training import tune_learned_speed as tuner


class TuneLearnedSpeedTest(unittest.TestCase):
    def test_invalid_lap_cannot_beat_clean_candidate(self):
        def lap(weights, track, cutoff, seed, params):
            if params == tuner._INITIAL:
                return 149.0, {"valid": True}
            if track == "Spa":
                return 301.0, {"valid": False}
            return 35.0, {"valid": True}

        with (
            patch.object(tuner, "_lap", side_effect=lap),
            patch.object(
                tuner, "ProcessPoolExecutor", side_effect=lambda max_workers, **_: ThreadPoolExecutor(max_workers)
            ),
            patch("builtins.print"),
        ):
            result = tuner.tune(Path("weights"), ["Spielberg", "Silverstone", "Spa"], 150.0, 0, 3, 1, 1)
        self.assertEqual(result, tuner._INITIAL)
