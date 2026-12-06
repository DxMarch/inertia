"""Bounded corrections to a frozen learned-perception driver."""

from pathlib import Path

import torch
from simulation.grand_prix.policy import Action, Observation
from torch import Tensor

from inertia.learned_driver import Driver as LearnedDriver
from inertia.perception.garage_policy import ActorCritic, camera_features, traffic_features

STEERING_DELTA_RAD = 0.012
SPEED_DELTA_MPS = 0.25


def correct(base: Action, latent: Tensor) -> Action:
    steer, speed = latent.tanh().tolist()
    return Action(
        min(0.4, max(-0.4, base.steering_rad + STEERING_DELTA_RAD * steer)),
        min(8.0, max(0.0, base.target_speed_mps + SPEED_DELTA_MPS * speed)),
        base.pit_request,
        base.pit_compound,
    )


class Driver(LearnedDriver):
    model: ActorCritic | None = None

    def load(self, weights_dir: Path | None) -> None:
        super().load(weights_dir)
        assert weights_dir is not None
        actor = weights_dir / "actor.pt"
        self.model = None
        if actor.exists():
            if not actor.is_file() or actor.resolve().parent != weights_dir.resolve():
                raise ValueError("residual actor must be a file in the staged weights directory")
            self.model = ActorCritic()
            self.model.load_state_dict(torch.load(actor, map_location="cpu", weights_only=True))
            self.model.eval()

    @torch.inference_mode()
    def drive(self, observation: Observation) -> Action:
        base = super().drive(observation)
        if self.model is None:
            return base
        image = torch.from_numpy(camera_features(observation.frame))[None]
        traffic = torch.from_numpy(traffic_features(observation))[None]
        mean, _ = self.model(image, torch.tensor([observation.speed_mps]), traffic)
        return correct(base, mean[0])
