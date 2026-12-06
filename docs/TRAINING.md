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

See [DATA.md](DATA.md) for what we've measured: cameras and resolution, sky
crop, colours, teacher speed labels, frame history and the missing radar.

## Compute

There is no team GPU. We train on Modal for now; training code should also run
locally, so we can switch to a good local GPU if we get one. Training code
lives in `inertia/training/` and must never be imported by race-time code.
For local training, install PyTorch with `uv sync --group train`.

### Modal

Every team member has hackathon credits on their own personal Modal workspace,
so jobs run in whichever workspace you're logged in to. Setup, once per machine:

```sh
uv sync                              # installs the Modal client (dev group)
uv run modal setup                   # browser login
uv run modal profile current         # check it's your workspace with the credits
```

Upload the dataset to a Modal Volume once per workspace, so jobs don't
re-upload 2.4 GB. It stays private to that workspace:

```sh
uv run modal volume create inertia-dataset
uv run modal volume put inertia-dataset data/gp-dataset /gp-dataset
uv run modal volume ls inertia-dataset /gp-dataset
```

Jobs mount the volume and read `/gp-dataset/manifest.json` and `/gp-dataset/shards/`.

### End-to-end imitation

Train one CNN to predict steering and target speed from the cropped onboard
camera, current speed, tyre wear (zero when absent), and count of cars ahead.
Training mixes both renderers and augments colours and horizontal reflections.
Zandvoort is not used for fitting or checkpoint selection; the trainer reports
held-out MAE and RMSE for both outputs, overall and by renderer. Pit and tyre
decisions still use the baseline strategy.

```sh
uv run modal run -m inertia.training.modal_e2e_imitation --run e2e-imitation-seed42
uv run modal volume get inertia-runs /e2e-imitation-seed42/e2e-imitation.pt <weights-dir>/e2e-imitation.pt
# Or train on a local GPU after uv sync --group train:
uv run --group train python -m inertia.training.e2e_imitation --output <weights-dir>
uv run --group train gp-sim lap --track spielberg --policy . \
  --entry-point inertia.perception.e2e_imitation:Drive --weights-dir <weights-dir>
```

Only `e2e-imitation.pt` is staged for inference; `metrics.json` is an experiment
output, not a weight file. The alternate entry point runs on CPU and does not
change the default submission driver.

## Evaluation

Evaluate offline on Zandvoort, then drive local laps with the public simulator
(see the [README](../README.md#local-simulator)). Model input is always 160×120
(Godot frames averaged down 2×), but the local renderer draws the track
differently, so a model trained only on Godot frames may behave differently there
(see [DATA.md](DATA.md#cameras)).
