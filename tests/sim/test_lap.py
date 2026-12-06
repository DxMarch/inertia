import unittest

from simulation.grand_prix.policy import Action

from inertia.driver import Driver
from inertia.sim.lap import LapConfig, run_lap


class LapTest(unittest.TestCase):
    def test_policy_drives_and_is_timed(self):
        result = run_lap(Driver().drive, LapConfig(track="random:2", cutoff_s=4.0, record=True, camera="cpu"))
        summary = result.summary
        self.assertEqual(summary["reason"], "cutoff")
        self.assertGreater(summary["progress_m"], 2.0)
        self.assertIn("p99", summary["drive_ms"])
        self.assertEqual(len(result.trace["tick"]), 80)  # 20 Hz for 4 s

    def test_teacher_drives_and_labels(self):
        config = LapConfig(
            track="spielberg",
            cutoff_s=3.0,
            teacher_drives=True,
            record=True,
            record_frames=True,
            width=320,
            height=240,
            camera="cpu",
        )
        trace = run_lap(None, config).trace
        self.assertEqual(trace["frame"].shape[1:], (240, 320, 3))
        self.assertTrue((abs(trace["teacher_steer"]) <= 0.4).all())

    def test_invalid_action_ends_lap(self):
        result = run_lap(lambda observation: "fast", LapConfig(cutoff_s=2.0, camera="cpu"))
        self.assertEqual(result.summary["reason"], "invalid_action")

    def test_offset_start(self):
        result = run_lap(
            lambda o: Action(0.0, 1.0), LapConfig(cutoff_s=1.0, start_s_m=50.0, start_lateral_m=0.3, camera="cpu")
        )
        self.assertEqual(result.summary["reason"], "cutoff")


if __name__ == "__main__":
    unittest.main()
