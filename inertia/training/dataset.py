"""Read the garage release one shard at a time, with a circuit-level split."""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simulation.grand_prix.policy import Action, Observation

TRAIN_TRACKS = frozenset({"spielberg", "spa", "silverstone"})
TEST_TRACKS = frozenset({"zandvoort"})


def pool_frame(frame: np.ndarray) -> np.ndarray:
    """Keep CPU-rendered frames intact and average Godot RGB over 2×2 blocks."""
    if frame.shape == (120, 160, 3):
        return frame
    if frame.shape != (240, 320, 3):
        raise ValueError(f"unsupported camera shape: {frame.shape}")
    pooled = frame.reshape(120, 2, 160, 2, 3).mean(axis=(1, 3), dtype=np.float32)
    return np.asarray(np.rint(pooled), dtype=np.uint8)


@dataclass(frozen=True)
class Shard:
    path: Path
    track: str
    renderer: str
    segment: str

    def load(self) -> dict[str, np.ndarray]:
        with np.load(self.path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}


@dataclass(frozen=True)
class Dataset:
    train: tuple[Shard, ...]
    test: tuple[Shard, ...]
    manifest_sha256: str

    @classmethod
    def open(cls, root: Path) -> "Dataset":
        manifest = (root / "manifest.json").read_bytes()
        train, test = [], []
        seen: set[str] = set()
        for row in json.loads(manifest)["shards"]:
            name = row["path"]
            if not name or Path(name).name != name or not name.endswith(".npz") or name in seen:
                raise ValueError(f"invalid or duplicate shard: {name!r}")
            seen.add(name)
            track = row["map"].casefold()
            shard = Shard(root / "shards" / name, track, row["renderer"], row["segment_type"])
            if track in TRAIN_TRACKS:
                train.append(shard)
            elif track in TEST_TRACKS:
                test.append(shard)
            else:
                raise ValueError(f"unknown circuit in manifest: {track}")
        if not train or not test:
            raise ValueError("manifest must contain both training circuits and held-out Zandvoort")
        return cls(tuple(train), tuple(test), hashlib.sha256(manifest).hexdigest())


def replay(shard: Shard) -> Iterator[tuple[Observation, Action, bool]]:
    """Yield recorded inputs and teacher actions; flag episode starts for driver resets."""
    with np.load(shard.path, allow_pickle=False) as data:
        frames, speeds, actions = data["frames"], data["speeds"], data["actions"]
        episodes, ticks = data["episode_ids"], data["ticks"]
        wear = data["tyre_wear"] if "tyre_wear" in data else np.full(len(ticks), np.nan)
    for i, (frame, speed, label, episode, tick, tyre_wear) in enumerate(
        zip(frames, speeds, actions, episodes, ticks, wear, strict=True)
    ):
        first = i == 0 or episode != episodes[i - 1] or tick <= ticks[i - 1]
        previous = frames[i - 1] if not first and episode >= 0 and tick == ticks[i - 1] + 1 else None
        observation = Observation(
            frame,
            float(speed),
            int(tick),
            "practice",
            None if np.isnan(tyre_wear) else float(tyre_wear),
            previous_frame=previous,
        )
        yield observation, Action(float(label[0]), float(label[1])), bool(first)
