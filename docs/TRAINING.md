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

Jobs mount the volume at `/data` and read `/data/gp-dataset/manifest.json` and
`/data/gp-dataset/shards/`.

## Model

`inertia/training/train.py` trains the camera CNN that `inertia/policy/cnn.py` runs:

- **Input:** Godot frames pooled 2× to 120×160, sky cropped to rows 46–118 (72×160),
  normalised with fixed constants. One frame, no measured speed: in the data the
  target speed almost equals the measured speed, so the net would learn to copy it.
- **Network:** 4 convolutions (24-32-48-64 channels; batch norm folded in at export),
  flatten, dropout 0.3, a 128-unit dense layer, then heads for one shared steering
  output, one speed output per dataset teacher, and an auxiliary curvature output.
  The driver uses the `map_teacher` speed head.
- **Data:** every Godot shard except `demo_vision_lap` (its teacher never finished a
  lap) and the stalled rows in `Silverstone_vision_lap`. Batches are balanced by
  teacher. Augmentation: horizontal flip, colour, grayscale, glare, blur, noise and
  ±2 px crop jitter, so the hidden circuits' colours don't throw it.
- **Training:** AdamW with a one-cycle schedule, 25 epochs, about a minute on an
  A10G. Zandvoort is held out unless `--all-tracks`; we keep the final epoch rather
  than picking one by its Zandvoort score. Shipped models train on all four tracks.

## Pipeline

```sh
uv run modal run inertia/training/preprocess.py                              # pool + label table -> /data/v1
uv run modal run inertia/training/train.py --name v1-heldout                  # Zandvoort held out
uv run modal run inertia/training/train.py --name v1-all --all-tracks         # the model we ship
uv run modal volume get inertia-dataset v1/runs/v1-all runs/                  # weights, reference, report
uv run python -m inertia.training.check_port runs/v1-all                      # NumPy == PyTorch
```

DAgger: collect rollouts with `inertia.training.dagger.collect` (see
[Simulator tools](#simulator-tools)), upload them to `/dagger/<iteration>/` on the
volume and pass `--dagger iter0,iter1` to `train.py`. They become a sixth teacher,
`dagger_oracle`, with `--dagger-share` (default 0.5) of each epoch's draws, and the
exported speed head switches to it; every 10th rollout file is held out as
`dagger_val` in `report.json`.

```sh
uv run modal volume put inertia-dataset runs/dagger/iter1 /dagger/iter1
uv run modal run inertia/training/train.py --name d1-all --all-tracks --dagger iter0,iter1
```

`runs/` is gitignored. Add a `driver_config.json` (see
[DRIVER.md](DRIVER.md#weights)), drive local laps, then publish as in
[SUBMITTING.md](SUBMITTING.md).

## Evaluation

Evaluate offline on Zandvoort, then drive local laps with the public simulator
(see the [README](../README.md#local-simulator)). Model input is always 160×120
(Godot frames averaged down 2×), but the local renderer draws the track
differently, so a model trained only on Godot frames may behave differently there
(see [DATA.md](DATA.md#cameras)).

## Simulator tools

Training-only tools in `inertia/training/` that run our `Driver` (or a privileged
map expert) in the public simulator's physics. They keep local state outside git:
in `$INERTIA_WORK` if set (`mlflow/`, `weights_runs/`), otherwise in `runs/`.

| Module | What it does |
| --- | --- |
| `run_laps` | Local `gp-sim` laps over tracks × seeds of the committed tree, offline and single-threaded like the worker; logs to MLflow |
| `sweep_speed` | `run_laps` for several `speed_gain` values, one MLflow run each |
| `tracking` | MLflow store (experiment `inertia-driver`, one run per `run_key` tag); `import-train <run dir>` logs a `report.json` |
| `race_harness` | Multi-car races (scenarios `one_ahead`, `grid`, `train`, `stopped`) with a radar built from true poses: tests the traffic layer, not vision |
| `dagger.expert` | Pure-pursuit expert on the centreline with a curvature speed profile |
| `dagger.rollout` | Closed-loop rollouts with the expert's labels, noise bursts, expert takeovers and track-edge margins |
| `dagger.collect` | DAgger data: our driver drives, the expert labels every visited state |
| `dagger.oracle_laps`, `dagger.margin_laps` | Expert laps over a grid of limits; our laps with the closest approach to the track edge |

```sh
uv run python -m inertia.training.run_laps --run-key d1-all --weights runs/d1-all --seeds 0 1
uv run python -m inertia.training.race_harness out.json --weights runs/d1-all --scenarios stopped one_ahead
uv run python -m inertia.training.dagger.collect runs/dagger/iter1 --weights runs/d1-all --lat 9 --brake 10
uv run mlflow ui --backend-store-uri sqlite:///runs/mlflow/mlflow.db
```

The tools switch the practice probe off, since rollouts use the `practice` phase.
The simulator camera is not the race's Godot camera, so DAgger frames come from a
different renderer than the garage dataset.

### Unattended Modal job

`inertia/training/offline_job.py` runs a whole iteration on Modal with no laptop
attached: a traffic sweep of the learner, one DAgger collection, held-out and
all-track training with `--dagger <prev>,<iteration>`, solo laps of all models,
a traffic check of the best new one and a recommended `candidate/` (never
uploaded). Results go to `/offline_job/<stamp>/` on the `inertia-dataset` volume.

```sh
uv run modal deploy inertia/training/train.py                                  # once
uv run modal run --detach inertia/training/offline_job.py --learner d1-all --prev iter0,iter1 --it-name iter2 --prefix d2
uv run modal volume get inertia-dataset offline_job/<stamp> runs/offline_job/
```

`--smoke` runs a one-track, one-epoch version first.
