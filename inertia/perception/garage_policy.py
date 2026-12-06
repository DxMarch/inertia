"""Camera actor shared by garage imitation, PPO and offline race inference."""

from pathlib import Path

import numpy as np
import torch
from simulation.grand_prix.policy import Action, Observation
from torch import Tensor, nn

from inertia.driver import Driver as RaceDriver

FEATURE_SHAPE = (30, 40, 3)


def camera_features(frame: np.ndarray) -> np.ndarray:
    h, w, channels = frame.shape
    if (h, w, channels) not in ((120, 160, 3), (240, 320, 3)):
        return np.zeros(FEATURE_SHAPE, dtype=np.uint8)
    if h == 240:
        frame = frame.reshape(120, 2, 160, 2, 3).mean(axis=(1, 3), dtype=np.float32)
    pooled = frame.reshape(30, 4, 40, 4, 3).mean(axis=(1, 3), dtype=np.float32)
    return np.asarray(np.rint(pooled), dtype=np.uint8)


def controls(latent: Tensor) -> Tensor:
    steer, speed = latent.unbind(-1)
    return torch.stack((0.4 * steer.tanh(), 4 * (1 + speed.tanh())), dim=-1)


class ActorCritic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(3601, 96), nn.LayerNorm(96), nn.Tanh(), nn.Linear(96, 64), nn.Tanh())
        self.actor = nn.Linear(64, 2)
        self.critic = nn.Linear(64, 1)
        self.log_std = nn.Parameter(torch.tensor([-2.1, -2.3]))

    def forward(self, frames: Tensor, speeds: Tensor) -> tuple[Tensor, Tensor]:
        inputs = torch.cat((frames.flatten(1).float() / 127.5 - 1, speeds.reshape(-1, 1) / 8), dim=1)
        hidden = self.body(inputs)
        return self.actor(hidden), self.critic(hidden).squeeze(-1)

    def std(self) -> Tensor:
        return self.log_std.clamp(-4.0, -1.0).exp()


class Driver(RaceDriver):
    def load(self, weights_dir: Path | None) -> None:
        super().load(weights_dir)
        if weights_dir is None:
            raise ValueError("garage policy weights are required")
        self.model = ActorCritic()
        self.model.load_state_dict(torch.load(weights_dir / "actor.pt", map_location="cpu", weights_only=True))
        self.model.eval()

    @torch.inference_mode()
    def drive(self, observation: Observation) -> Action:
        image = torch.from_numpy(camera_features(observation.frame))[None]
        mean, _ = self.model(image, torch.tensor([observation.speed_mps]))
        steering, speed = controls(mean)[0].tolist()
        request, compound = self._pit(observation)
        return Action(steering, speed, request, compound)
