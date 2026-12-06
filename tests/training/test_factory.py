import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
from simulation.grand_prix.policy import Action

from inertia.perception.cv_planner import DEFAULT_PARAMS, PlannerParams
from inertia.training.benchmark import ReplayEvaluator, rank_models, render
from inertia.training.casimir_policy import POLICY, publish
from inertia.training.dataset import Dataset, pool_frame, replay
from inertia.training.factory import train_model
from inertia.training.model_registry import ModelRegistry
from inertia.training.policies import MeanDriver, PolicySpec, registry, train_mean


def write_fixture(root: Path) -> None:
    shards = root / "shards"
    shards.mkdir(parents=True)
    rows = []
    for track in ("Spielberg", "Zandvoort"):
        name = f"{track}_vision_lap.npz"
        rows.append({"map": track, "path": name, "renderer": "godot", "segment_type": "vision_lap"})
        speeds = np.array([1.0, 2.0, 3.0, 4.0])
        actions = np.column_stack((speeds * 0.05, speeds + 1))
        frames = np.broadcast_to(np.arange(4, dtype=np.uint8)[:, None, None, None], (4, 240, 320, 3))
        np.savez_compressed(
            shards / name,
            frames=frames,
            speeds=speeds,
            actions=actions,
            episode_ids=[1, 1, 1, 2],
            ticks=[0, 1, 3, 0],
            tyre_wear=[np.nan, 0.3, np.nan, np.nan],
        )
    (root / "manifest.json").write_text(json.dumps({"shards": rows}))


class FactoryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        write_fixture(self.root / "dataset")
        self.dataset = Dataset.open(self.root / "dataset")
        self.models = ModelRegistry(self.root / "models")

    def test_replay_uses_circuit_holdout_and_only_consecutive_history(self):
        self.assertEqual([shard.track for shard in self.dataset.train], ["spielberg"])
        self.assertEqual([shard.track for shard in self.dataset.test], ["zandvoort"])
        samples = list(replay(self.dataset.test[0]))
        self.assertEqual([first for _, _, first in samples], [True, False, False, True])
        self.assertEqual([obs.previous_frame is not None for obs, _, _ in samples], [False, True, False, False])
        self.assertEqual(samples[1][0].tyre_wear, 0.3)
        self.assertIsNone(samples[0][0].tyre_wear)
        self.assertEqual(samples[0][1].target_speed_mps, 2.0)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[0:2, 0:2] = np.array([[0, 2], [4, 6]])[:, :, None]
        np.testing.assert_array_equal(pool_frame(frame)[0, 0], [3, 3, 3])

    def test_plugin_registration_and_training_only_gets_train_split(self):
        module = ModuleType("user_policy")

        def train(shards, weights_dir, *, seed):
            self.assertEqual([shard.track for shard in shards], ["spielberg"])
            self.assertEqual(seed, 123)
            train_mean(shards, weights_dir, seed=seed)

        module.POLICIES = [PolicySpec("user-policy", MeanDriver, train)]
        with patch.dict(sys.modules, {module.__name__: module}):
            spec = registry([module.__name__])["user-policy"]
            with self.assertRaisesRegex(ValueError, "duplicate policy"):
                registry([module.__name__, module.__name__])
        record = train_model(spec, self.dataset, self.models, seed=123)
        self.assertEqual(record.seed, 123)
        self.assertEqual(record.manifest_sha256, self.dataset.manifest_sha256)
        self.assertEqual(record.metrics["frames"], 4)

    def test_benchmarks_pinned_external_policy_without_replacing_factory_imports(self):
        checkout = self.root / "checkout"
        package = checkout / "inertia"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        (checkout / "driver.py").write_text("from inertia.external import Drive\n")
        (package / "external.py").write_text(
            "from simulation.grand_prix.policy import Action\n"
            "class Drive:\n"
            "    def load(self, weights):\n"
            "        self.speed = float((weights / 'driver_config.json').read_text())\n"
            "        self.config = {'practice_probe': 1.0}\n"
            "    def drive(self, observation):\n"
            "        if observation.phase == 'practice' and self.config['practice_probe']:\n"
            "            raise AssertionError('replay ran the camera probe')\n"
            "        return Action(0.0, self.speed)\n"
            "    def choose_starting_tyre(self, info): return 'soft'\n"
        )
        weights = self.root / "weights"
        weights.mkdir()
        (weights / "driver_config.json").write_text("2.0")
        pin = {"driver_config.json": sha256(b"2.0").hexdigest()}
        original = sys.modules["inertia"]
        with (
            patch("inertia.training.casimir_policy._check_checkout") as check,
            patch("inertia.training.casimir_policy.WEIGHTS_SHA256", pin),
        ):
            record = publish(checkout, weights, self.models)
            with self.assertRaisesRegex(ValueError, "does not match"):
                (weights / "driver_config.json").write_text("3.0")
                publish(checkout, weights, self.models)
            specs = registry(["inertia.training.casimir_policy"])
            driver = specs[POLICY].driver()
            driver.load(self.models.path(POLICY, record.version) / "weights")
            self.assertEqual(driver.choose_starting_tyre({}), "soft")
            rows, missing = rank_models(specs, self.models, ReplayEvaluator(self.dataset.test), policies=[POLICY])
        self.assertGreater(check.call_count, 2)
        self.assertEqual([(row.policy, row.version) for row in rows], [(POLICY, record.version)])
        self.assertEqual(missing, [])
        self.assertIs(sys.modules["inertia"], original)

    def test_replay_resets_driver_between_independent_poses(self):
        shard = self.dataset.test[0]
        arrays = shard.load()
        arrays["episode_ids"] = np.array([1, -1, -1, 2])
        np.savez_compressed(shard.path, **arrays)

        class StatefulDriver:
            used = False

            def drive(self, observation):
                if self.used or observation.previous_frame is not None:
                    raise AssertionError("state carried between independent poses")
                self.used = True
                return Action(observation.speed_mps * 0.05, observation.speed_mps + 1)

        evaluation = ReplayEvaluator((shard,))(StatefulDriver)
        self.assertEqual(evaluation.metrics["frames"], 4)
        self.assertAlmostEqual(evaluation.score, 0.0)

    def test_registry_keeps_versions_fetches_and_does_not_publish_failed_training(self):
        spec = registry()["mean"]
        first = train_model(spec, self.dataset, self.models)
        second = train_model(spec, self.dataset, self.models)
        self.assertNotEqual(first.version, second.version)
        self.assertCountEqual(self.models.list(), [first, second])
        destination = self.root / "download"
        self.models.fetch(first.policy, first.version, destination)
        self.assertTrue((destination / "weights" / "mean.json").is_file())
        with self.assertRaises(ValueError):
            self.models.path("../outside", first.version)
        with self.assertRaisesRegex(RuntimeError, "training failed"), self.models.stage("mean", "failure") as stage:
            (stage / "metadata.json").write_text("{}")
            raise RuntimeError("training failed")
        self.assertCountEqual(self.models.list(), [first, second])

    def test_benchmark_ranks_both_baselines_and_reports_missing_policies(self):
        specs = registry()
        train_model(specs["mean"], self.dataset, self.models)
        evaluator = ReplayEvaluator(self.dataset.test)
        _, missing = rank_models(specs, self.models, evaluator)
        self.assertEqual(missing, ["speed-linear"])
        train_model(specs["speed-linear"], self.dataset, self.models)
        rows, missing = rank_models(specs, self.models, evaluator)
        self.assertEqual(missing, [])
        self.assertEqual([row.policy for row in rows], ["speed-linear", "mean"])
        self.assertAlmostEqual(rows[0].evaluation.score, 0.0)
        self.assertAlmostEqual(rows[1].evaluation.metrics["target_speed_mae_mps"], 1.0)
        self.assertIn("1,speed-linear,", render(rows, "csv"))
        self.assertIn("| 2 | mean |", render(rows, "markdown"))
        rows, missing = rank_models({"mean": specs["mean"]}, self.models, evaluator, policies=["mean"])
        self.assertEqual([row.policy for row in rows], ["mean"])
        self.assertEqual(missing, [])

    def test_benchmark_includes_both_classical_planner_presets(self):
        specs = registry(["inertia.training.cv_planner_policy"])
        presets = {"cv-planner-untuned": PlannerParams(), "cv-planner-tuned": DEFAULT_PARAMS}
        for name, params in presets.items():
            record = train_model(specs[name], self.dataset, self.models)
            artifact = self.models.path(name, record.version) / "weights" / "planner.json"
            self.assertEqual(json.loads(artifact.read_text()), asdict(params))
        for name in ("mean", "speed-linear"):
            train_model(specs[name], self.dataset, self.models)
        rows, missing = rank_models(specs, self.models, ReplayEvaluator(self.dataset.test))
        self.assertEqual(missing, [])
        self.assertCountEqual([row.policy for row in rows], [*presets, "mean", "speed-linear"])
        for row in rows:
            self.assertEqual(row.evaluation.metrics["frames"], 4)

    def test_benchmark_accepts_all_policy_plugins_in_one_registry(self):
        specs = registry(
            [
                "inertia.training.cv_planner_policy",
                "inertia.training.e2e_factory",
                "inertia.training.learned_plugin",
                "inertia.training.lap_memory_plugin",
            ]
        )
        self.assertCountEqual(
            specs,
            [
                "mean",
                "speed-linear",
                "cv-planner-untuned",
                "cv-planner-tuned",
                "e2e-imitation",
                "learned-perception",
                "lap-memory",
            ],
        )
        for spec in specs.values():
            self.assertTrue(callable(spec.driver().drive))
