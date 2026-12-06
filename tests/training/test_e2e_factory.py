import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from inertia.perception.e2e_inputs import WEIGHTS_FILE


@unittest.skipUnless(find_spec("inertia.training.policies") and find_spec("torch"), "factory and torch are required")
class E2EFactoryTest(unittest.TestCase):
    def test_factory_trains_registers_and_ranks_checkpoint(self):
        from inertia.training.benchmark import ReplayEvaluator, rank_models
        from inertia.training.dataset import Dataset, Shard
        from inertia.training.factory import train_model
        from inertia.training.model_registry import ModelRegistry
        from inertia.training.policies import registry

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for track in ("spielberg", "zandvoort"):
                np.savez(
                    root / f"{track}.npz",
                    frames=np.zeros((2, 120, 160, 3), dtype=np.uint8),
                    speeds=[1.0, 2.0],
                    tyre_wear=[np.nan, 0.2],
                    opponents_ahead=[0, 1],
                    actions=[[0.0, 4.0], [0.1, 3.0]],
                    episode_ids=[1, 1],
                    ticks=[0, 1],
                )
            dataset = Dataset(
                (Shard(root / "spielberg.npz", "spielberg", "numpy", "race_overtake"),),
                (Shard(root / "zandvoort.npz", "zandvoort", "numpy", "race_overtake"),),
                "fixture",
            )
            models = ModelRegistry(root / "models")
            specs = registry(["inertia.training.e2e_factory"])
            name = "e2e-imitation"
            with patch("inertia.training.e2e_imitation.DEFAULT_EPOCHS", 1):
                record = train_model(specs[name], dataset, models, seed=42)
            self.assertTrue((models.path(name, record.version) / "weights" / WEIGHTS_FILE).is_file())
            ranked, missing = rank_models(specs, models, ReplayEvaluator(dataset.test))
            self.assertEqual(missing, ["mean", "speed-linear"])
            self.assertEqual(ranked[0].policy, name)
            self.assertEqual(ranked[0].evaluation.metrics["frames"], 2)
