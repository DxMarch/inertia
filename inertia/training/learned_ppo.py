"""Train and gate a bounded PPO residual against the frozen PR #17 policy."""

import hashlib
import json
import os
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from shutil import copyfile
from typing import Any

import torch
from simulation.grand_prix.circuits import EVENT_TRACKS
from simulation.grand_prix.policy import Action, Observation
from torch import Tensor

from inertia.learned_driver import Driver as BaseDriver
from inertia.perception.garage_policy import ActorCritic
from inertia.perception.learned import CHECKPOINT
from inertia.perception.learned_residual import SPEED_DELTA_MPS, STEERING_DELTA_RAD, Driver, correct
from inertia.racesim.race import RaceConfig, run_race
from inertia.training.dataset import TRAIN_TRACKS, Shard
from inertia.training.garage_ppo import (
    OPPONENTS,
    PIT_WINDOW,
    RACE_LAPS,
    Episode,
    ResidualCollector,
    ppo_update,
    warm_start,
)
from inertia.training.policies import PolicySpec
from inertia.training.simulator import SIM_TAG, simulator_metadata, verify_simulator

POLICY_NAME = "learned-residual-ppo"
BASE_COMMIT = "0bdca48c0080d6a9841065acb22a4f6d4a46a6fe"
BASE_VERSION = "20261206-0938-learned-v2"
BASE_SHA256 = "f47acb1abcace5fcabf974d6d82d5f8a42a210f282a906b9e25a21423b145578"
VALIDATION_SEEDS = (12, 23, 34)
VALIDATION_TRACKS = tuple(track for track in EVENT_TRACKS if track.casefold() in TRAIN_TRACKS)
UPDATES = 40
CHECKPOINT_EVERY = 5
ROLLOUTS_PER_UPDATE = 12
ANCHOR_WEIGHT = 0.5

Trial = tuple[Path, str, int, bool]
Rollout = tuple[Path, dict[str, Tensor], str, int, int]
Score = tuple[int, int, int, int, float]


class LearnedCollector(ResidualCollector):
    def __init__(
        self, model: ActorCritic, device: torch.device, episode: Episode, base: BaseDriver, *, seed: int
    ) -> None:
        super().__init__(model, device, episode, seed=seed)
        self.base = base

    def choose_starting_tyre(self, race_info: Mapping[str, Any]) -> str:
        self.episode.finish_distance = float(race_info["track_length_m"]) * int(race_info["total_laps"])
        return self.base.choose_starting_tyre(race_info)

    def action(self, observation: Observation, latent: Tensor) -> Action:
        return correct(self.base.drive(observation), latent)


def _race_config(track: str, seed: int, grid_slot: int = OPPONENTS) -> RaceConfig:
    return RaceConfig(
        track=track,
        seed=seed,
        opponents=OPPONENTS,
        grid_slot=grid_slot,
        laps=RACE_LAPS,
        pit_window=PIT_WINDOW,
        random_look=False,
    )


def _rollout_config(track: str, seed: int, grid_slot: int = OPPONENTS) -> RaceConfig:
    config = _race_config(track, seed, grid_slot)
    config.start_light_count = 0
    return config


def _rollout(job: Rollout) -> tuple[Episode, dict[str, Any]]:
    weights, state, track, seed, grid_slot = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = ActorCritic()
    model.load_state_dict(state)
    config = _rollout_config(track, seed, grid_slot)
    episode = Episode(config.grid_slot)
    base = BaseDriver()
    base.load(weights)
    result = run_race(
        LearnedCollector(model, torch.device("cpu"), episode, base, seed=seed), config, on_tick=episode.on_tick
    )
    episode.finish(result)
    episode.car = None
    return episode, {**_summary(result), "seed": seed, "grid_slot": grid_slot, "reward": sum(episode.rewards)}


def _summary(result: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in result.items() if key not in ("classification", "penalties", "late_reply_events")
    }


def _evaluate(trial: Trial) -> dict[str, Any]:
    weights, track, seed, residual = trial
    torch.set_num_threads(1)
    driver = Driver() if residual else BaseDriver()
    driver.load(weights)
    return {**_summary(run_race(driver, _race_config(track, seed))), "seed": seed, **simulator_metadata()}


def _validation(weights: Path, pool: ProcessPoolExecutor, *, residual: bool) -> list[dict[str, Any]]:
    trials = ((weights, track, seed, residual) for seed, track in product(VALIDATION_SEEDS, VALIDATION_TRACKS))
    return list(pool.map(_evaluate, trials))


def _score(races: list[dict[str, Any]]) -> Score:
    """Safety first: disqualifications, at-fault contacts, strikes, then scoring finishes and adjusted time."""
    return (
        sum(r["retired"] == "black_flag" for r in races),
        sum(int(r["contact_strikes"]) for r in races),
        sum(int(r["strikes"]) for r in races),
        sum(int(r["scores"]) for r in races),
        sum(float(r["adjusted_race_time_s"] or 0.0) for r in races if r["scores"]),
    )


def _safety(score: Score) -> int:
    return score[0] * 100 + score[1] + score[2]


def beats_base(candidate: Score, base: Score) -> bool:
    """Never more disqualifications or fewer scoring finishes; strictly safer, or as safe and faster."""
    if candidate[0] > base[0] or candidate[3] < base[3]:
        return False
    if _safety(candidate) != _safety(base):
        return _safety(candidate) < _safety(base)
    return candidate[3] > base[3] or candidate[4] < base[4]


def _ranking(score: Score) -> tuple[float, ...]:
    return (-score[0], -score[1], -score[2], score[3], -score[4])


def train_learned_residual(shards: tuple[Shard, ...], weights_dir: Path, *, seed: int) -> None:
    verify_simulator()
    base_checkpoint = weights_dir / CHECKPOINT
    if hashlib.sha256(base_checkpoint.read_bytes()).hexdigest() != BASE_SHA256:
        raise ValueError(f"expected the frozen PR #17 teacher artifact {BASE_VERSION}")
    candidate = weights_dir.parent / "candidate"
    candidate.mkdir()
    copyfile(base_checkpoint, candidate / CHECKPOINT)
    challenger = weights_dir.parent / "challenger"
    challenger.mkdir()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    model = warm_start(shards, seed, device)
    with torch.no_grad():
        model.actor.weight.zero_()
        model.actor.bias.zero_()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    races: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    selected_update = challenger_update = 0
    selected_score: Score | None = None
    challenger_score: Score | None = None
    selected_actor = weights_dir / "actor.pt"
    candidate_actor = candidate / "actor.pt"

    workers = max(1, min(ROLLOUTS_PER_UPDATE, (os.cpu_count() or 2) - 1))
    print(f"Learned residual PPO on {device} with {workers} rollout workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        base_races = _validation(weights_dir, pool, residual=False)
        base_score = _score(base_races)
        print(f"PR #17 validation (dq, at-fault contacts, strikes, scores, time): {base_score}", flush=True)
        for index in range(UPDATES):
            update = index + 1
            state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            jobs = [
                (
                    weights_dir,
                    state,
                    VALIDATION_TRACKS[(index * ROLLOUTS_PER_UPDATE + k) % len(VALIDATION_TRACKS)],
                    seed + 1000 + index * ROLLOUTS_PER_UPDATE + k,
                    k % (OPPONENTS + 1),
                )
                for k in range(ROLLOUTS_PER_UPDATE)
            ]
            rollouts = list(pool.map(_rollout, jobs))
            episodes = [episode for episode, _ in rollouts]
            ppo_update(model, optimizer, episodes, device, anchor_weight=ANCHOR_WEIGHT)
            batch = [{**summary, **simulator_metadata(), "update": update} for _, summary in rollouts]
            races.extend(batch)
            if update % CHECKPOINT_EVERY == 0 or update == UPDATES:
                torch.save(model.state_dict(), candidate_actor)
                validation = _validation(candidate, pool, residual=True)
                score = _score(validation)
                accepted = beats_base(score, base_score)
                if challenger_score is None or _ranking(score) > _ranking(challenger_score):
                    challenger_score, challenger_update = score, update
                    copyfile(candidate_actor, challenger / "actor.pt")
                if accepted and (selected_score is None or _ranking(score) > _ranking(selected_score)):
                    selected_score, selected_update = score, update
                    copyfile(candidate_actor, selected_actor)
                checkpoints.append(
                    {
                        "update": update,
                        "disqualifications": score[0],
                        "at_fault_contacts": score[1],
                        "strikes": score[2],
                        "scores": score[3],
                        "scoring_time_s": score[4],
                        "beats_base": accepted,
                        "races": validation,
                    }
                )
                print(
                    f"Checkpoint {update}: {score}; beats base: {accepted}; selected update: {selected_update}",
                    flush=True,
                )
            metadata = {
                **simulator_metadata(),
                "simulator_tag_url": f"https://github.com/DxMarch/inertia/tree/{SIM_TAG}",
                "base_commit": BASE_COMMIT,
                "base_version": BASE_VERSION,
                "base_sha256": BASE_SHA256,
                "device": str(device),
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                "rollout_workers": workers,
                "updates": UPDATES,
                "rollouts_per_update": ROLLOUTS_PER_UPDATE,
                "opponents": "racesim BOT_SKILL bots with per-car talent spread",
                "renderer": "numpy",
                "look": "dataset",
                "augmented_actor_input": True,
                "anchor_weight": ANCHOR_WEIGHT,
                "steering_delta_rad": STEERING_DELTA_RAD,
                "speed_delta_mps": SPEED_DELTA_MPS,
                "validation_seeds": VALIDATION_SEEDS,
                "validation_tracks": VALIDATION_TRACKS,
                "selection": "dq, at-fault contacts, strikes, then scoring finishes and adjusted time",
                "base_score": base_score,
                "base_races": base_races,
                "selected_update": selected_update,
                "challenger_update": challenger_update,
                "checkpoints": checkpoints,
                "races": races,
            }
            (weights_dir.parent / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
            print(
                f"Learned residual {update}/{UPDATES}: mean reward="
                f"{sum(r['reward'] for r in batch) / len(batch):.1f}, "
                f"strikes={sum(r['strikes'] for r in batch)}, at-fault contacts="
                f"{sum(r['contact_strikes'] for r in batch)}, scores={sum(r['scores'] for r in batch)}",
                flush=True,
            )
    candidate_actor.unlink()
    (candidate / CHECKPOINT).unlink()
    candidate.rmdir()


POLICIES = (PolicySpec(POLICY_NAME, Driver, train_learned_residual),)
