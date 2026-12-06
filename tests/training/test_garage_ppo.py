import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires uv sync --group train")
class GaragePPOTest(unittest.TestCase):
    def test_tagged_simulator_digest_rejects_modified_tree(self):
        from inertia.training.garage_ppo import verify_simulator

        verify_simulator()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "race.py").write_text("changed")
            with self.assertRaisesRegex(RuntimeError, "rl-sim-2026-12-06"):
                verify_simulator(root)

    def test_camera_pooling_and_gae(self):
        from inertia.perception.garage_policy import camera_features
        from inertia.training.garage_ppo import advantages

        frame = np.random.default_rng(3).integers(0, 256, (120, 160, 3), dtype=np.uint8)
        np.testing.assert_array_equal(camera_features(frame), camera_features(frame.repeat(2, 0).repeat(2, 1)))
        np.testing.assert_allclose(advantages(np.array([1.0, 2.0]), np.array([0.5, 0.25]), 0.9, 1.0), [2.3, 1.75])

    def test_race_rollout_updates_actor_and_reloads_for_inference(self):
        import torch
        from simulation.grand_prix.policy import Action, Observation

        from inertia.perception.garage_policy import ActorCritic, Driver
        from inertia.racesim.race import RaceConfig, run_race
        from inertia.training.garage_ppo import Collector, Episode, ppo_update
        from inertia.training.policies import registry

        torch.manual_seed(0)
        model = ActorCritic()
        device = torch.device("cpu")
        episode = Episode()
        result = run_race(Collector(model, device, episode), RaceConfig(cutoff_s=0.2), on_tick=episode.on_tick)
        episode.finish(result)
        self.assertEqual(len(episode.rewards), 4)
        self.assertEqual(len(episode.rewards), len(episode.values))
        self.assertLess(episode.rewards[-1], -5)
        before = model.actor.weight.detach().clone()
        ppo_update(model, torch.optim.Adam(model.parameters(), lr=1e-3), [episode], device)
        self.assertFalse(torch.equal(before, model.actor.weight))
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder)
            torch.save(model.state_dict(), weights / "actor.pt")
            spec = registry(["inertia.training.garage_ppo"])["garage-ppo"]
            driver = spec.driver()
            self.assertIsInstance(driver, Driver)
            driver.load(weights)
            action = driver.drive(Observation(np.zeros((120, 160, 3), dtype=np.uint8), 3.0, 0, "practice"))
            self.assertIsInstance(action, Action)
            self.assertLessEqual(abs(action.steering_rad), 0.4)
            self.assertGreaterEqual(action.target_speed_mps, 0)
            self.assertLessEqual(action.target_speed_mps, 8)
