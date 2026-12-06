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

The trainer mounts the volume at `/dataset`, so the dataset root in the
container is `/dataset/gp-dataset`.

## Steering and curvature CNN

This policy learns teacher steering in radians and unsigned road curvature in
1/m from the garage dataset, including both renderers. It uses a single
160×120 RGB frame, crops the sky inside the model, and augments training
frames with colour jitter and horizontal flips. The model never learns the
teachers' speed targets. Zandvoort stays out of training and tuning.

```sh
# Modal L4; leave checkpoint in the private inertia-runs volume
uv run modal run --detach -m inertia.training.modal_learned_perception \
  --epochs 18 --run-id learned-perception-v1
mkdir -p weights/learned-perception
uv run modal volume get inertia-runs /learned-perception-v1/learned-perception.pt \
  weights/learned-perception/learned-perception.pt

# Alternatively, train the same network on a local GPU
uv run --group train python -m inertia.training.learned_perception \
  --dataset data/gp-dataset --output weights/learned-perception
```

The alternate entry point is `inertia.learned_driver:Driver`. It requires the
exported TorchScript checkpoint and runs inference on the CPU, leaving the
stock `driver:Drive` unchanged. Its speed limit scales as the square root of
grip over curvature, also accounting for the requested steering angle.
It reduces commanded speed further when entering a bend too fast and uses
the stock tyre and mandatory-stop logic.

```sh
# Tune on the training circuits with the same solo-lap engine as gp-sim lap
uv run --group train python -m inertia.training.tune_learned_speed \
  --weights-dir weights/learned-perception --tracks Spielberg Silverstone Spa

# Evaluate the policy, separately from the speed search
uv run --group train gp-sim lap --track Zandvoort --policy . \
  --entry-point inertia.learned_driver:Driver --weights-dir weights/learned-perception
```

With the [model factory](https://github.com/DxMarch/inertia/pull/14) present, the
same trainer and driver can be ranked alongside other approaches:

```sh
uv run python -m inertia.training --backend modal \
  --plugin inertia.training.learned_plugin train learned-perception --gpu L4 --seed 42
uv run python -m inertia.training --backend modal \
  --plugin inertia.training.learned_plugin benchmark
```

Pass the other approaches' plug-ins to the benchmark as well when their
artifacts are in the registry. Replay scores compare against the teachers'
speed labels; use solo laps to judge the independently tuned speed formula.

## Evaluation

Evaluate offline on Zandvoort, then drive local laps with the public simulator
(see the [README](../README.md#local-simulator)). Model input is always 160×120
(Godot frames averaged down 2×), but the local renderer draws the track
differently, so a model trained only on Godot frames may behave differently there
(see [DATA.md](DATA.md#cameras)).
