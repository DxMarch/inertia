"""Train and gate a bounded PPO residual against the frozen PR #17 policy."""

import hashlib
import json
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
from inertia.training.simulator import simulator_metadata, verify_simulator

POLICY_NAME = "learned-residual-ppo"
BASE_COMMIT = "0bdca48c0080d6a9841065acb22a4f6d4a46a6fe"
BASE_VERSION = "20261206-0938-learned-v2"
BASE_SHA256 = "f47acb1abcace5fcabf974d6d82d5f8a42a210f282a906b9e25a21423b145578"
VALIDATION_SEEDS = (12, 23, 34)
VALIDATION_TRACKS = tuple(track for track in EVENT_TRACKS if track.casefold() in TRAIN_TRACKS)
CHECKPOINT_UPDATES = (3, 6, 9, 12)
ANCHOR_WEIGHT = 0.5

Trial = tuple[Path, str, int, bool]
Score = tuple[int, int]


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


def _race_config(track: str, seed: int) -> RaceConfig:
    return RaceConfig(
        track=track,
        seed=seed,
        opponents=OPPONENTS,
        grid_slot=OPPONENTS,
        difficulty="medium",
        laps=RACE_LAPS,
        pit_window=PIT_WINDOW,
        random_look=False,
    )


def _rollout_config(track: str, seed: int) -> RaceConfig:
    config = _race_config(track, seed)
    config.start_light_count = 0
    return config


def _evaluate(trial: Trial) -> dict[str, Any]:
    weights, track, seed, residual = trial
    driver = Driver() if residual else BaseDriver()
    driver.load(weights)
    return {**run_race(driver, _race_config(track, seed)), "seed": seed, **simulator_metadata()}


def _validation(weights: Path, pool: ProcessPoolExecutor, *, residual: bool) -> list[dict[str, Any]]:
    trials = ((weights, track, seed, residual) for seed, track in product(VALIDATION_SEEDS, VALIDATION_TRACKS))
    return list(pool.map(_evaluate, trials))


def _score(races: list[dict[str, Any]]) -> Score:
    return sum(int(r["scores"]) for r in races), sum(int(r["strikes"]) for r in races)


def beats_base(candidate: Score, base: Score) -> bool:
    return candidate[0] >= base[0] and candidate[1] < base[1]


def _ranking(score: Score) -> tuple[int, int]:
    return score[0], -score[1]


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

    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        base_races = _validation(weights_dir, pool, residual=False)
        base_score = _score(base_races)
        print(f"PR #17 validation: {base_score[0]} scoring finishes, {base_score[1]} strikes", flush=True)
        for index in range(CHECKPOINT_UPDATES[-1]):
            update = index + 1
            track = VALIDATION_TRACKS[index % len(VALIDATION_TRACKS)]
            config = _rollout_config(track, seed + 100 + index)
            episode = Episode(config.grid_slot)
            base = BaseDriver()
            base.load(weights_dir)
            driver = LearnedCollector(model, device, episode, base, seed=config.seed)
            result = run_race(driver, config, on_tick=episode.on_tick)
            episode.finish(result)
            ppo_update(model, optimizer, [episode], device, anchor_weight=ANCHOR_WEIGHT)
            races.append({**result, "seed": config.seed, **simulator_metadata()})
            if update in CHECKPOINT_UPDATES:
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
                        "scores": score[0],
                        "strikes": score[1],
                        "beats_base": accepted,
                        "races": validation,
                    }
                )
                print(
                    f"Checkpoint {update}: {score[0]} scoring finishes, {score[1]} strikes; "
                    f"beats base: {accepted}; selected update: {selected_update}",
                    flush=True,
                )
            metadata = {
                **simulator_metadata(),
                "base_commit": BASE_COMMIT,
                "base_version": BASE_VERSION,
                "base_sha256": BASE_SHA256,
                "device": str(device),
                "renderer": "numpy",
                "look": "dataset",
                "augmented_actor_input": True,
                "anchor_weight": ANCHOR_WEIGHT,
                "steering_delta_rad": STEERING_DELTA_RAD,
                "speed_delta_mps": SPEED_DELTA_MPS,
                "validation_seeds": VALIDATION_SEEDS,
                "validation_tracks": VALIDATION_TRACKS,
                "base_scores": base_score[0],
                "base_strikes": base_score[1],
                "base_races": base_races,
                "selected_update": selected_update,
                "challenger_update": challenger_update,
                "checkpoints": checkpoints,
                "races": races,
            }
            (weights_dir.parent / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
            print(
                f"Learned residual {update}/{CHECKPOINT_UPDATES[-1]} {track}: strikes={result['strikes']}", flush=True
            )
    candidate_actor.unlink()
    (candidate / CHECKPOINT).unlink()
    candidate.rmdir()


POLICIES = (PolicySpec(POLICY_NAME, Driver, train_learned_residual),)
