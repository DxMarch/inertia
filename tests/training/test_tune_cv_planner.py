import unittest

from inertia.perception.cv_planner import PlannerParams
from inertia.training.tune_cv_planner import Evaluation, _beats_reference


def evaluation(**times: float | None) -> Evaluation:
    return Evaluation(
        PlannerParams(),
        [{"track": track, "valid": lap_time is not None, "lap_time_s": lap_time} for track, lap_time in times.items()],
    )


class TuningScoreTest(unittest.TestCase):
    def test_clean_completions_rank_ahead_of_time(self) -> None:
        all_clean = evaluation(Spielberg=78.0, Spa=125.0)
        partial = evaluation(Spielberg=60.0, Spa=None)
        self.assertLess(all_clean.rank, partial.rank)

    def test_validation_requires_improvement_without_losing_any_clean_track(self) -> None:
        reference = evaluation(Spielberg=78.0, Spa=125.0, Zandvoort=None)
        self.assertFalse(_beats_reference(reference, reference))
        self.assertFalse(_beats_reference(evaluation(Spielberg=None, Spa=115.0, Zandvoort=70.0), reference))
        self.assertTrue(_beats_reference(evaluation(Spielberg=77.0, Spa=123.0, Zandvoort=None), reference))
