import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires uv sync --group train")
class GaragePPOTest(unittest.TestCase):
    def test_residual_augmentation_is_seeded_and_does_not_change_the_frame(self):
        import torch

        from inertia.training import garage_ppo

        frame = np.arange(120 * 160 * 3, dtype=np.uint8).reshape(120, 160, 3)
        original = frame.copy()
        model = garage_ppo.ActorCritic()
        device = torch.device("cpu")
        normal = garage_ppo.Collector(model, device, garage_ppo.Episode(0))
        one = garage_ppo.ResidualCollector(model, device, garage_ppo.Episode(0), seed=4)
        two = garage_ppo.ResidualCollector(model, device, garage_ppo.Episode(0), seed=4)
        augmented = one.image_features(frame)
        np.testing.assert_array_equal(augmented, two.image_features(frame))
        np.testing.assert_array_equal(frame, original)
        self.assertEqual(augmented.shape, normal.image_features(frame).shape)
        self.assertEqual(augmented.dtype, np.uint8)
        self.assertFalse(np.array_equal(augmented, normal.image_features(frame)))

    def test_residual_curriculum_excludes_held_out_tracks_in_both_stages(self):
        import torch

        from inertia.racesim.race import Car
        from inertia.training import garage_ppo
        from inertia.training.dataset import TRAIN_TRACKS

        def fake_race(driver, config, *, on_tick):
            cars = [Car(i, (0, 0, 0), "medium") for i in range(config.opponents + 1)]
            on_tick(0, cars, np.zeros((len(cars), 3)))
            return {"scores": False, "strikes": 0, "laps_completed": 0}

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(garage_ppo, "warm_start", return_value=garage_ppo.ActorCritic()),
            patch.object(garage_ppo, "run_race", side_effect=fake_race) as race,
            patch.object(
                garage_ppo, "evaluate_residual", side_effect=[(0, -4, 3, 1.0), (1, -5, 1, 1.0), (1, -6, 2, 2.0)]
            ),
            patch.object(garage_ppo, "ppo_update"),
            patch.object(torch.cuda, "is_available", return_value=False),
        ):
            weights = Path(folder) / "weights"
            weights.mkdir()
            staged = garage_ppo.ActorCritic()
            torch.save(staged.state_dict(), weights / "actor.pt")
            garage_ppo.train_residual((), weights, seed=0)
            garage_ppo.warm_start.assert_not_called()
            metadata = json.loads((Path(folder) / "training.json").read_text())
            self.assertEqual(metadata["selected_update"], 9)
            self.assertEqual(metadata["look"], "dataset")
            self.assertTrue((weights / "actor.pt").is_file())
            self.assertTrue((Path(folder) / "latest" / "actor.pt").is_file())

        configs = [call.args[1] for call in race.call_args_list]
        self.assertEqual({cfg.pit_window for cfg in configs}, {(2, 2)})
        self.assertTrue(all(not cfg.random_look for cfg in configs))
        self.assertEqual([cfg.opponents for cfg in configs], [1] * 3 + [3] * 9)
        for opponents in (1, 3):
            self.assertEqual({cfg.track.casefold() for cfg in configs if cfg.opponents == opponents}, TRAIN_TRACKS)

    def test_residual_policy_starts_from_teacher_and_preserves_pit_request(self):
        import torch
        from simulation.grand_prix.policy import Observation

        from inertia.perception.garage_policy import ActorCritic
        from inertia.perception.race_lines import Driver, plan, residual_action
        from inertia.training.policies import registry

        observation = Observation(np.zeros((120, 160, 3), dtype=np.uint8), 3.0, 0, "race")
        teacher = plan(observation)
        action = residual_action(observation, torch.zeros(2), (True, "hard"))
        self.assertEqual(action.steering_rad, teacher.steering_rad)
        self.assertEqual(action.target_speed_mps, teacher.target_speed_mps)
        self.assertTrue(action.pit_request)
        self.assertEqual(action.pit_compound, "hard")
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder)
            model = ActorCritic()
            with torch.no_grad():
                model.actor.weight.zero_()
                model.actor.bias.zero_()
            torch.save(model.state_dict(), weights / "actor.pt")
            driver = registry(["inertia.training.garage_ppo"])["garage-residual-ppo"].driver()
            self.assertIsInstance(driver, Driver)
            driver.load(weights)
            self.assertEqual(driver.drive(observation), teacher)

    def test_residual_traffic_evaluation_uses_simulators_distance_based_cutoff(self):
        from inertia.training import garage_ppo

        results = [{"finished": True}, {"scores": False, "strikes": 2, "laps_completed": 2.75}]
        with (
            patch.object(garage_ppo, "ResidualDriver"),
            patch.object(garage_ppo, "run_race", side_effect=results) as race,
        ):
            score = garage_ppo.evaluate_residual(Path("weights"), ("Spa",), seed=0)

        self.assertEqual(score, (0, -2, 1, 2.75))
        solo, traffic = [call.args[1] for call in race.call_args_list]
        self.assertEqual((solo.laps, solo.cutoff_s), (1, 150.0))
        self.assertEqual((traffic.laps, traffic.cutoff_s), (3, None))
        self.assertFalse(solo.random_look)
        self.assertFalse(traffic.random_look)

    def test_tagged_simulator_digest_rejects_modified_tree(self):
        from inertia.training.garage_ppo import verify_simulator

        verify_simulator()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "race.py").write_text("changed")
            with self.assertRaisesRegex(RuntimeError, "rl-sim-multicar-2026-12-06-v5"):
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
        episode = Episode(3)
        config = RaceConfig(cutoff_s=0.2, opponents=3, grid_slot=3, start_light_count=0)
        result = run_race(Collector(model, device, episode), config, on_tick=episode.on_tick)
        self.assertEqual(result["cars"], 4)
        self.assertTrue(any(radar.any() for radar in episode.traffic))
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
            spec = registry(["inertia.training.garage_ppo"])["garage-multicar-ppo"]
            driver = spec.driver()
            self.assertIsInstance(driver, Driver)
            driver.load(weights)
            action = driver.drive(Observation(np.zeros((120, 160, 3), dtype=np.uint8), 3.0, 0, "practice"))
            self.assertIsInstance(action, Action)
            self.assertLessEqual(abs(action.steering_rad), 0.4)
            self.assertGreaterEqual(action.target_speed_mps, 0)
            self.assertLessEqual(action.target_speed_mps, 8)

    def test_contact_penalty_and_fifth_strike_affect_reward(self):
        from inertia.racesim.race import Car
        from inertia.training.garage_ppo import Episode

        car = Car(index=0, colour=(0, 0, 0), compound="medium")
        episode = Episode(0)
        episode.on_tick(0, [car], np.zeros((1, 3)))
        car.strikes, car.contact_strikes, car.penalty_s = 1, 1, 5
        episode.on_tick(1, [car], np.zeros((1, 3)))
        self.assertAlmostEqual(episode.rewards[-1], -11.08)
        car.strikes, car.contact_strikes, car.penalty_s, car.retired = 5, 5, 25, "black_flag"
        episode.finish({"scores": False})
        self.assertAlmostEqual(episode.rewards[-1], -62.08)

    def test_settling_penalties_does_not_credit_progress_past_finish(self):
        from inertia.racesim.race import Car
        from inertia.training.garage_ppo import Episode

        car = Car(index=0, colour=(0, 0, 0), compound="medium", travelled=299.8, penalty_s=5)
        episode = Episode(0, finish_distance=300.0)
        episode.on_tick(0, [car], np.zeros((1, 3)))
        car.finished_at, car.travelled = 80.0, 315.0
        episode.on_tick(1, [car], np.zeros((1, 3)))
        episode.finish({"scores": True})
        np.testing.assert_allclose(episode.rewards, [12.12])
