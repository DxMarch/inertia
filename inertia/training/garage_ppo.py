"""Warm-start a camera policy from garage actions, then improve it with PPO."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from simulation.grand_prix.circuits import EVENT_TRACKS
from simulation.grand_prix.policy import Action, Observation
from torch import Tensor
from torch.distributions import Normal

from inertia.perception.garage_policy import ActorCritic, Driver, camera_features, controls, traffic_features
from inertia.perception.race_lines import Driver as ResidualDriver
from inertia.perception.race_lines import residual_action
from inertia.racesim.pit import SERVER_PHASES
from inertia.racesim.race import Car, RaceConfig, run_race
from inertia.training.dataset import TEST_TRACKS, TRAIN_TRACKS, Shard
from inertia.training.policies import PolicySpec
from inertia.training.race_look import dataset_look

SIM_TAG, SIM_COMMIT, SIM_DIGEST = (
    "rl-sim-multicar-2026-12-06-v4",
    "c40f4040ff4a28e2a4b1bd6e97e4c178d2a1b2cf",
    "07da2f732b919f7a3567ee0e71cf6ae5a0556314cfaccfa8fc940ce0529522c8",
)
SIM_ROOT = Path(__file__).resolve().parents[1] / "racesim"
BC_EPOCHS = 5
PPO_UPDATES = 4
ROLLOUT_TICKS = 1024
RACE_LAPS = 3
PIT_WINDOW = (2, 2)
OPPONENTS = 3
DIFFICULTY = "medium"
TRACKS = tuple(sorted(TRAIN_TRACKS)) + ("BrandsHatch", "Budapest", "Monza")


def verify_simulator(root: Path = SIM_ROOT) -> None:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_file() and not any(p.startswith(".") or p == "__pycache__" for p in relative.parts):
            digest.update(relative.as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != SIM_DIGEST:
        raise RuntimeError(f"race simulator files do not match {SIM_TAG} ({SIM_COMMIT})")


def warm_start(shards: tuple[Shard, ...], seed: int, device: torch.device) -> ActorCritic:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ActorCritic()
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    images, speeds, labels = [], [], []
    for shard in shards:
        with np.load(shard.path, allow_pickle=False) as source:
            actions = source["actions"]
            frames = source["frames"]
            if len(actions) == 0:
                continue
            indices = rng.choice(len(actions), min(768, len(actions)), replace=False)
            images.append(np.stack([camera_features(frames[i]) for i in indices]))
            speeds.append(source["speeds"][indices])
            labels.append(actions[indices, :2])
    if not images:
        raise ValueError("no garage training frames")
    frame_data = torch.as_tensor(np.concatenate(images), device=device)
    speed_data = torch.as_tensor(np.concatenate(speeds), device=device, dtype=torch.float32)
    target = torch.as_tensor(np.concatenate(labels), device=device, dtype=torch.float32)
    scale = torch.tensor([0.4, 8.0], device=device)
    for epoch in range(BC_EPOCHS):
        total = torch.zeros((), device=device)
        for batch in torch.randperm(len(target), device=device).split(256):
            mean, _ = model(frame_data[batch], speed_data[batch])
            loss = ((controls(mean) - target[batch]) / scale).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        print(
            f"BC epoch {epoch + 1}/{BC_EPOCHS}: {len(target)} frames, loss={float(total) / len(target):.5f}", flush=True
        )
    return model


def advantages(rewards: np.ndarray, values: np.ndarray, gamma: float = 0.99, lam: float = 0.95) -> np.ndarray:
    result = np.empty_like(values)
    carry, following = 0.0, 0.0
    for i in reversed(range(len(rewards))):
        delta = float(rewards[i]) + gamma * following - float(values[i])
        carry = delta + gamma * lam * carry
        result[i] = carry
        following = float(values[i])
    return result


@dataclass
class Episode:
    grid_slot: int
    images: list[np.ndarray] = field(default_factory=list)
    speeds: list[float] = field(default_factory=list)
    traffic: list[np.ndarray] = field(default_factory=list)
    latent: list[list[float]] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    controlled: list[bool] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    travelled: float = 0.0
    strikes: int = 0
    penalty_s: float = 0.0
    car: Car | None = None
    finish_distance: float | None = None

    def on_tick(self, tick: int, cars: list[Car], poses: np.ndarray) -> None:
        car = cars[self.grid_slot]
        if car.retired is not None or car.finished_at is not None:
            return
        if tick:
            self.rewards.append(self.reward(car))
        self.car = car
        self.travelled, self.strikes, self.penalty_s = car.travelled, car.strikes, car.penalty_s

    def reward(self, car: Car) -> float:
        travelled = (
            self.finish_distance if car.finished_at is not None and self.finish_distance is not None else car.travelled
        )
        return (
            travelled
            - self.travelled
            - 0.08
            - 0.3 * car.off_track
            - 6 * (car.strikes - self.strikes)
            - (car.penalty_s - self.penalty_s)
        )

    def finish(self, result: dict[str, Any]) -> None:
        assert self.car is not None
        outcome = 12 if result["scores"] else -6
        self.rewards.append(self.reward(self.car) + outcome - 12 * (self.car.retired == "black_flag"))


class Collector(Driver):
    def __init__(self, model: ActorCritic, device: torch.device, episode: Episode) -> None:
        super().__init__()
        self.model, self.device, self.episode = model, device, episode

    def action(self, observation: Observation, latent: Tensor) -> Action:
        steering, speed = controls(latent).tolist()
        request, compound = self._pit(observation)
        return Action(steering, speed, request, compound)

    def choose_starting_tyre(self, race_info: Mapping[str, Any]) -> str:
        self.episode.finish_distance = float(race_info["track_length_m"]) * int(race_info["total_laps"])
        return super().choose_starting_tyre(race_info)

    def image_features(self, frame: np.ndarray) -> np.ndarray:
        return camera_features(frame)

    @torch.no_grad()
    def drive(self, observation: Observation) -> Action:
        image = self.image_features(observation.frame)
        traffic = traffic_features(observation)
        mean, value = self.model(
            torch.as_tensor(image, device=self.device)[None],
            torch.tensor([observation.speed_mps], device=self.device),
            torch.as_tensor(traffic, device=self.device)[None],
        )
        dist = Normal(mean, self.model.std())
        latent = dist.sample()
        log_prob = dist.log_prob(latent).sum(-1)
        packed = torch.cat((latent[0], value, log_prob)).tolist()
        self.episode.images.append(image)
        self.episode.speeds.append(observation.speed_mps)
        self.episode.traffic.append(traffic)
        self.episode.latent.append(packed[:2])
        self.episode.values.append(packed[2])
        self.episode.log_probs.append(packed[3])
        situation = observation.situation
        self.episode.controlled.append(situation is None or situation.pit_status not in SERVER_PHASES)
        return self.action(observation, latent[0])


class ResidualCollector(Collector):
    def __init__(self, model: ActorCritic, device: torch.device, episode: Episode, *, seed: int) -> None:
        super().__init__(model, device, episode)
        rng = np.random.default_rng(seed)
        self.brightness = float(rng.uniform(-10, 10))
        self.contrast = float(rng.uniform(0.9, 1.1))
        self.dy, self.dx = (int(value) for value in rng.integers(-1, 2, size=2))

    def image_features(self, frame: np.ndarray) -> np.ndarray:
        image = super().image_features(frame)
        height, width = image.shape[:2]
        padded = np.pad(image, ((1, 1), (1, 1), (0, 0)), mode="edge")
        shifted = padded[1 + self.dy : 1 + self.dy + height, 1 + self.dx : 1 + self.dx + width]
        adjusted = (shifted.astype(np.float32) - 127.5) * self.contrast + 127.5 + self.brightness
        return np.asarray(np.clip(np.rint(adjusted), 0, 255), dtype=np.uint8)

    def action(self, observation: Observation, latent: Tensor) -> Action:
        return residual_action(observation, latent, self._pit(observation))


def ppo_update(
    model: ActorCritic, optimizer: torch.optim.Optimizer, episodes: list[Episode], device: torch.device
) -> None:
    def batch(key: str, dtype: torch.dtype) -> Tensor:
        return torch.as_tensor(np.concatenate([getattr(ep, key) for ep in episodes]), device=device, dtype=dtype)

    images = batch("images", torch.uint8)
    speeds = batch("speeds", torch.float32)
    traffic = batch("traffic", torch.float32)
    latent = batch("latent", torch.float32)
    log_probs = batch("log_probs", torch.float32)
    mask = batch("controlled", torch.bool)
    adv = torch.as_tensor(
        np.concatenate([advantages(np.array(ep.rewards), np.array(ep.values)) for ep in episodes]),
        device=device,
        dtype=torch.float32,
    )
    returns = adv + batch("values", torch.float32)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    for _ in range(4):
        for indices in torch.randperm(len(adv), device=device).split(256):
            mean, value = model(images[indices], speeds[indices], traffic[indices])
            dist = Normal(mean, model.std())
            ratio = (dist.log_prob(latent[indices]).sum(-1) - log_probs[indices]).exp()
            surrogate = torch.minimum(ratio * adv[indices], ratio.clamp(0.8, 1.2) * adv[indices])
            controlled = mask[indices]
            policy_loss = -(surrogate * controlled).sum() / controlled.sum().clamp_min(1)
            value_loss = (value - returns[indices]).square().mean()
            loss = policy_loss + 0.25 * value_loss - 0.002 * dist.entropy().sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()


def train_bc(shards: tuple[Shard, ...], weights_dir: Path, *, seed: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = warm_start(shards, seed, device)
    torch.save(model.state_dict(), weights_dir / "actor.pt")


def train_ppo(shards: tuple[Shard, ...], weights_dir: Path, *, seed: int) -> None:
    verify_simulator()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PPO simulator: {SIM_TAG} {SIM_COMMIT}; device: {device}", flush=True)
    model = warm_start(shards, seed, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=8e-5)
    races: list[dict[str, Any]] = []
    for update in range(PPO_UPDATES):
        episodes: list[Episode] = []
        ticks = 0
        while ticks < ROLLOUT_TICKS and len(episodes) < 12:
            index = len(races)
            config = RaceConfig(
                track=TRACKS[index % len(TRACKS)],
                seed=seed + index,
                laps=RACE_LAPS,
                pit_window=PIT_WINDOW,
                renderer="numpy",
                cutoff_s=240.0,
                opponents=OPPONENTS,
                difficulty=DIFFICULTY,
                grid_slot=index % (OPPONENTS + 1),
                max_strikes=5,
                start_light_count=0,
            )
            ep = Episode(config.grid_slot)
            result = run_race(Collector(model, device, ep), config, on_tick=ep.on_tick)
            ep.finish(result)
            episodes.append(ep)
            ticks += len(ep.values)
            races.append(
                {
                    **result,
                    "seed": config.seed,
                    "grid_slot": config.grid_slot,
                    "ticks": len(ep.values),
                    "reward": sum(ep.rewards),
                }
            )
        ppo_update(model, optimizer, episodes, device)
        print(
            f"PPO {update + 1}/{PPO_UPDATES}: {ticks} ticks, {len(episodes)} races, "
            f"mean reward={np.mean([sum(ep.rewards) for ep in episodes]):.1f}",
            flush=True,
        )
    torch.save(model.state_dict(), weights_dir / "actor.pt")
    (weights_dir.parent / "training.json").write_text(
        json.dumps(
            {
                "simulator_tag": SIM_TAG,
                "simulator_commit": SIM_COMMIT,
                "simulator_tree_sha256": SIM_DIGEST,
                "renderer": "numpy",
                "opponents": OPPONENTS,
                "difficulty": DIFFICULTY,
                "max_strikes": 5,
                "pit_window": PIT_WINDOW,
                "device": str(device),
                "updates": PPO_UPDATES,
                "races": races,
            },
            indent=2,
        )
        + "\n"
    )


def evaluate_residual(weights_dir: Path, tracks: tuple[str, ...], seed: int) -> tuple[int, int, int, float]:
    scoring, solo_laps, strikes, progress = 0, 0, 0, 0.0
    for track in tracks:
        for opponents, laps in ((0, 1), (OPPONENTS, RACE_LAPS)):
            driver = ResidualDriver()
            driver.load(weights_dir)
            with dataset_look():
                result = run_race(
                    driver,
                    RaceConfig(
                        track=track,
                        seed=seed,
                        opponents=opponents,
                        grid_slot=opponents,
                        laps=laps,
                        pit_window=PIT_WINDOW,
                        cutoff_s=None if opponents else 150.0,
                    ),
                )
            if opponents:
                scoring += int(result["scores"])
                strikes += int(result["strikes"])
                progress += float(result["laps_completed"])
            else:
                solo_laps += int(result["finished"])
    return scoring, -strikes, solo_laps, progress


def train_residual(shards: tuple[Shard, ...], weights_dir: Path, *, seed: int) -> None:
    verify_simulator()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor_path = weights_dir / "actor.pt"
    if actor_path.exists():
        torch.manual_seed(seed)
        model = ActorCritic()
        model.load_state_dict(torch.load(actor_path, map_location="cpu", weights_only=True))
        model.to(device)
        print("Resuming residual PPO from staged actor weights", flush=True)
    else:
        model = warm_start(shards, seed, device)
        with torch.no_grad():
            model.actor.weight.zero_()
            model.actor.bias.zero_()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    races: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    best: tuple[int, int, int, float] | None = None
    selected_update = 0
    metadata = weights_dir.parent / "training.json"
    latest = weights_dir.parent / "latest"
    latest.mkdir()
    tracks = tuple(track for track in EVENT_TRACKS if track.casefold() not in TEST_TRACKS)
    curriculum = [(2, 1, "easy")] * 3 + [(3, 3, "medium")] * 9
    print(f"Residual PPO simulator: {SIM_TAG} {SIM_COMMIT}; device: {device}", flush=True)
    for laps, opponents, difficulty in curriculum:
        index = len(races)
        track = tracks[index % len(tracks)]
        config = RaceConfig(
            track=track,
            seed=seed + index,
            laps=laps,
            pit_window=PIT_WINDOW,
            opponents=opponents,
            difficulty=difficulty,
            grid_slot=opponents,
            cutoff_s=450,
            start_light_count=0,
        )
        ep = Episode(config.grid_slot)
        with dataset_look():
            result = run_race(ResidualCollector(model, device, ep, seed=config.seed), config, on_tick=ep.on_tick)
        ep.finish(result)
        ppo_update(model, optimizer, [ep], device)
        races.append(
            {
                **result,
                "seed": config.seed,
                "difficulty": difficulty,
                "ticks": len(ep.values),
                "reward": sum(ep.rewards),
            }
        )
        torch.save(model.state_dict(), latest / "actor.pt")
        update = index + 1
        if update in (3, 9, len(curriculum)):
            score = evaluate_residual(latest, tracks, seed + len(curriculum))
            checkpoints.append(
                {
                    "update": update,
                    "traffic_scoring_finishes": score[0],
                    "traffic_strikes": -score[1],
                    "solo_laps": score[2],
                    "traffic_laps": score[3],
                }
            )
            if best is None or score > best:
                best = score
                selected_update = update
                torch.save(model.state_dict(), actor_path)
        metadata.write_text(
            json.dumps(
                {
                    "simulator_tag": SIM_TAG,
                    "simulator_commit": SIM_COMMIT,
                    "simulator_tree_sha256": SIM_DIGEST,
                    "device": str(device),
                    "renderer": "numpy",
                    "look": "dataset",
                    "augmented_actor_input": True,
                    "races": races,
                    "checkpoints": checkpoints,
                    "selected_update": selected_update,
                },
                indent=2,
            )
            + "\n"
        )
        print(
            f"Residual PPO {update}/{len(curriculum)} {track}: scores={result['scores']}, "
            f"strikes={result['strikes']}, laps={result['laps_completed']}, reward={sum(ep.rewards):.1f}",
            flush=True,
        )


POLICIES = (
    PolicySpec("garage-multicar-bc", Driver, train_bc),
    PolicySpec("garage-multicar-ppo", Driver, train_ppo),
    PolicySpec("garage-residual-ppo", ResidualDriver, train_residual),
)
