import importlib.util
import sys
import unittest
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from simulation.grand_prix.policy import Action

HAS_TORCH = importlib.util.find_spec("torch") is not None


class LearnedBaseCLITest(unittest.TestCase):
    def test_modal_training_forwards_the_supplied_teacher(self):
        from inertia.training.__main__ import main

        @dataclass
        class Record:
            policy: str = "learned-residual-ppo"

        remote = Mock(return_value=Record())
        modal_app = SimpleNamespace(
            app=SimpleNamespace(run=nullcontext),
            train_remote=SimpleNamespace(with_options=lambda **kwargs: SimpleNamespace(remote=remote)),
        )
        with (
            TemporaryDirectory() as folder,
            patch.dict(
                sys.modules,
                {"inertia.training.modal_app": modal_app, "modal": SimpleNamespace(enable_output=nullcontext)},
            ),
            patch("inertia.training.__main__.registry", return_value={"learned-residual-ppo": None}),
            redirect_stdout(StringIO()),
        ):
            teacher = Path(folder) / "teacher.pt"
            teacher.write_bytes(b"test teacher")
            main(["--backend", "modal", "train", "learned-residual-ppo", "--learned-base", str(teacher)])
        remote.assert_called_once_with("learned-residual-ppo", [], 0, None, b"test teacher")


@unittest.skipUnless(HAS_TORCH, "requires uv sync --group train")
class LearnedPPOTest(unittest.TestCase):
    def test_correction_is_bounded_and_keeps_pit_action(self):
        import torch

        from inertia.perception.learned_residual import SPEED_DELTA_MPS, STEERING_DELTA_RAD, correct

        base = Action(0.2, 4.0, True, "soft")
        self.assertEqual(correct(base, torch.zeros(2)), base)
        action = correct(base, torch.tensor([100.0, -100.0]))
        self.assertAlmostEqual(action.steering_rad, base.steering_rad + STEERING_DELTA_RAD)
        self.assertAlmostEqual(action.target_speed_mps, base.target_speed_mps - SPEED_DELTA_MPS)
        self.assertTrue(action.pit_request)
        self.assertEqual(action.pit_compound, "soft")

    def test_checkpoint_requires_at_least_as_many_scores_and_strictly_fewer_strikes(self):
        from inertia.training.learned_ppo import beats_base

        base = (5, 8)
        self.assertTrue(beats_base((5, 7), base))
        self.assertTrue(beats_base((6, 7), base))
        self.assertFalse(beats_base((4, 7), base))
        self.assertFalse(beats_base((6, 8), base))

    def test_validation_pairs_all_training_tracks_with_each_seed(self):
        from inertia.training import learned_ppo

        with patch.object(learned_ppo, "run_race", return_value={}) as run, patch.object(learned_ppo, "BaseDriver"):
            for track in learned_ppo.VALIDATION_TRACKS:
                for seed in learned_ppo.VALIDATION_SEEDS:
                    learned_ppo._evaluate((Path("base"), track, seed, False))
        configs = [call.args[1] for call in run.call_args_list]
        self.assertEqual({c.track.casefold() for c in configs}, {"spielberg", "spa", "silverstone"})
        self.assertEqual(len({(c.track, c.seed) for c in configs}), 9)
        self.assertTrue(all(c.opponents == 3 and not c.random_look and c.pit_window == (2, 2) for c in configs))
        self.assertTrue(all(c.start_light_count > 0 for c in configs))

    def test_ppo_rollouts_start_at_lights_out(self):
        from inertia.training.learned_ppo import _rollout_config

        self.assertEqual(_rollout_config("Spa", 100).start_light_count, 0)

    def test_missing_residual_uses_unmodified_teacher_action(self):
        from inertia.perception.learned_residual import Driver, LearnedDriver

        expected = Action(-0.1, 2.0, True, "medium")
        with (
            TemporaryDirectory() as folder,
            patch.object(LearnedDriver, "load"),
            patch.object(LearnedDriver, "drive", return_value=expected),
        ):
            driver = Driver()
            driver.load(Path(folder))
            self.assertIs(driver.drive(object()), expected)
