import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from simulation.grand_prix.policy import Action, Observation

from inertia.training.collect_e2e_recovery import Collector


class CollectorTest(unittest.TestCase):
    def test_uses_original_expert_speed_on_a_clear_straight(self):
        collector = Collector(seed=11)
        frame = np.full((120, 160, 3), 90, dtype=np.uint8)
        action = collector(Observation(frame, 4.0, 0, "practice"))
        self.assertAlmostEqual(action.target_speed_mps, 6.8)
        self.assertAlmostEqual(collector.actions[0][1], 6.8)

    def test_collects_expert_labels_even_when_student_drives(self):
        student = Mock(return_value=Action(0.08, 4.0))
        collector = Collector(seed=11, student=student)
        collector.expert.drive = Mock(return_value=Action(0.01, 4.5))
        observation = Observation(np.zeros((120, 160, 3), dtype=np.uint8), 3.5, 0, "practice")
        self.assertEqual(collector(observation), student.return_value)
        student.return_value = Action(-0.3, 5.0)
        self.assertEqual(collector(observation), Action(0.01, 4.5))

        with TemporaryDirectory() as directory:
            path = Path(directory) / "recovery.npz"
            collector.save(path)
            with np.load(path, allow_pickle=False) as shard:
                np.testing.assert_allclose(shard["actions"], [[0.01, 4.5], [0.01, 4.5]])
                np.testing.assert_array_equal(shard["speeds"], [3.5, 3.5])
                self.assertEqual(shard["frames"].shape, (2, 120, 160, 3))

    @unittest.skipUnless(find_spec("torch"), "optional training group not installed")
    def test_training_repeats_only_recovery_frames(self):
        import torch

        from inertia.training.e2e_imitation import fit

        frames = torch.zeros(3, 3, 80, 160, dtype=torch.uint8)
        targets = torch.tensor([[0.0, 0.2], [0.0, 0.4], [0.0, 0.8]])
        with patch(
            "inertia.training.e2e_imitation.augment", side_effect=lambda frames, targets: (frames, targets)
        ) as a:
            fit(
                frames,
                torch.zeros(3, 3),
                targets,
                epochs=1,
                batch_size=6,
                seed=42,
                device=torch.device("cpu"),
                recovery_frames=1,
                recovery_repeats=3,
            )
        seen = a.call_args.args[1][:, 1]
        torch.testing.assert_close(seen.sort().values, torch.tensor([0.2, 0.4, 0.8, 0.8, 0.8]))
