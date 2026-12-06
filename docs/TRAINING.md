# Training

## Dataset

The garage dataset, extracted to `data/gp-dataset/` (gitignored). Don't publish
or mirror it, and never upload it with weights.

| Pinned release | |
| --- | --- |
| Archive | `grand-prix-driving-dataset-expanded.zip` |
| Hugging Face revision | `06e1fb52918ce8dacbce09f97fd24e1268612b7a` |
| Size | 2,579,837,959 bytes, 40 shards, 67,843 frames |
| SHA-256 | `117be506f208c040af213bb5f9a352bba085869b53a8b009f860827d5c2af8ad` |

`manifest.json` lists every shard with its SHA-256 and the train/test split:
**train on Spielberg, Spa and Silverstone; test on Zandvoort.**

Each shard (`shards/<Circuit>_<segment>.npz`, load with `allow_pickle=False`)
holds per-frame arrays: `frames` (uint8 RGB), `speeds`, `actions` (steering rad,
target speed m/s), `tyre_wear` (NaN when solo), `pit_requests`, `has_traffic`,
`opponents_ahead`, `is_recovery`, `episode_ids`, `ticks`, `curvature_per_m`.

| Segment | Frames | Contents |
| --- | --- | --- |
| `map_reference` | 13,135 | Laps by a map-aware teacher, plus perturbed poses |
| `vision_lap`, `demo_vision_lap` | 14,455 | Laps by camera-only drivers, plus perturbations |
| `recovery`, `crash_recovery`, `corner` | 10,445 | Returning from off-line poses, near-crash restarts, tight corners |
| `race_grid`, `race_traffic_tyrewear`, `race_godot` | 17,808 | Four-car races with tyre wear and pit requests |
| `race_overtake` | 12,000 | Two-car overtakes, **older 160×120 renderer** |

## Caveats

- **Skip `race_overtake` images:** they come from a different renderer than the race camera.
- **Target speed depends on the teacher**, not the track: caps of 3.2, 5.05, 5.3,
  5.4 and 6.8 m/s, and `vision_lap` sometimes outputs 0. Steering labels are
  consistent (±0.4 rad).
- **The top ~40% of each frame is sky.** Crop it.
- **Ground colour differs per circuit** (green, olive, orange-brown); hidden
  circuits may differ again. Augment colours so the model relies on road edges.
- **Frame history:** only pair rows with the same `episode_ids` and consecutive
  `ticks`. Race shards are recorded every 2–8 ticks, so they have no true history.
- **No radar:** the dataset has only `opponents_ahead`, not the 4-slot radar, so
  radar use must be hand-written.
- Spielberg's race shards contain no pit requests.

## Compute

There is no team GPU: training runs on Modal. The hackathon credits are on one
team member's personal Modal workspace, so jobs must run in that workspace.
Training code lives in `inertia/training/` and must never be imported by
race-time code. For local training, install PyTorch with `uv sync --group train`.

Modal setup, once per machine:

```sh
uv sync                              # installs the Modal client (dev group)
uv run modal setup                   # browser login
uv run modal profile current         # must be the workspace with the credits
```

Upload the dataset to a Modal Volume once, so jobs don't re-upload 2.4 GB.
It stays private to the workspace:

```sh
uv run modal volume create inertia-dataset
uv run modal volume put inertia-dataset data/gp-dataset /gp-dataset
uv run modal volume ls inertia-dataset /gp-dataset
```

Jobs mount the volume and read `/gp-dataset/manifest.json` and `/gp-dataset/shards/`.
How to launch a training job will be documented with the Modal app itself.

Evaluate offline on Zandvoort, then drive local laps with the public simulator
(see the [README](../README.md#local-simulator)). Its camera is 160×120, not the
competition's 320×240 Godot view, so a model trained only on Godot frames may
behave differently there.
