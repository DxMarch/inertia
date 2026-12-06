# Training

## Dataset

Download the archive from the [team garage](https://cognition-grand-prix.vercel.app/garage),
verify its SHA-256 below, and extract it to `data/gp-dataset/` (gitignored).
Don't publish or mirror it, and never upload it with weights.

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

Check `uv run modal volume ls inertia-dataset /gp-dataset/shards` first. If all
40 shards are already present, reuse the volume. Otherwise, upload the
extracted dataset once per workspace; it stays private:

```sh
uv run modal volume create inertia-dataset
uv run modal volume put inertia-dataset data/gp-dataset /gp-dataset
uv run modal volume ls inertia-dataset /gp-dataset
```

Both workflows read `gp-dataset/manifest.json` and `gp-dataset/shards/` from
the same volume. The model factory mounts it at `/dataset`; the CNN pipeline
mounts it at `/data`.

## Model factory

Use `uv run python -m inertia.training` with `train POLICY`, `list`,
`fetch POLICY VERSION DESTINATION`, or `benchmark [--format csv]`. By default
the dataset is `data/gp-dataset` and artifacts are stored under `data/models`;
override with `--dataset` and `--registry` before the subcommand. `train` prints
the version, seed, manifest SHA-256 and held-out metrics. `fetch` copies a model
to a new directory; its `weights/` is what the race driver loads.

For remote training or ranking, use the same commands with `--backend modal`:

```sh
uv run python -m inertia.training --backend modal train mean
uv run python -m inertia.training --backend modal list
uv run python -m inertia.training --backend modal benchmark --format csv --lap-details solo-laps.json
```

The `inertia-model-factory` app uses the existing `inertia-dataset` Volume and
creates the private `inertia-model-registry` Volume for versioned artifacts.
The trainer defaults to CPU; add `--gpu A10G` after the policy for a GPU job.

### Register a policy

Put a training-only adapter under `inertia/training/`. Export a list or tuple
of `PolicySpec(name, driver, train)` as `POLICIES` and pass the module name via
`--plugin inertia.training.my_adapter` before `train` or `benchmark` (repeat for
multiple modules). For Modal, keep plug-in code under `inertia/` so it ships
with the job.

```python
from inertia.my_policy import Driver
from inertia.training.policies import PolicySpec


def train(shards, weights_dir, *, seed):
    # Fit on shards and write the files that Driver.load(weights_dir) will read.
    ...


POLICIES = (PolicySpec("my-policy", Driver, train),)
```

The trainer receives only the training circuit shards. Each `Shard` has
`track`, `segment`, and `renderer` fields and a `load()` method returning its
arrays. Training can filter shards, use `shard.path` to load selected arrays,
or use `dataset.pool_frame` for 160×120 input. The inference `Driver` is a
no-argument constructor with `load(weights_dir)` and `drive(observation)`, as
in the [runner contract](DRIVER.md). Keep its code outside `inertia/training/`
and keep the training adapter out of race-time imports.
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

The leaderboard runs one closed-loop solo lap per registered artifact on
Spielberg, Silverstone, Spa and Zandvoort, using the same engine as
`gp-sim lap`. Each lap starts with a fresh driver, seed 0 and a 130 s
simulated cutoff (override with `--cutoff SECONDS`). Modal runs these jobs
in parallel. The leaderboard orders by most valid laps, then fastest total
time for drivers with four valid laps. Otherwise ties favor more completed
laps (including ones invalidated by track limits), greater mean progress
across circuits, fewer collisions, and fewer track-limit excursions. Offline
score is the final performance tiebreaker. Use `--lap-details PATH` to save
per-track completion, elapsed time, stop reason, progress, excursions and
action p50/p99/max latency as JSON. Latency measures the driver call only,
not rendering, loading or transport; it does not enforce a deadline.

Offline score is the mean of steering MAE / 0.8 rad and speed MAE / 8 m/s
(lower is better). Replay uses the same held-out Zandvoort frames for every
artifact, with a fresh driver per episode or independent pose. It supplies
recorded camera/speed and available tyre wear, not reconstructed opponent
radar or race situation. Use `--offline-only` to skip laps and show steering
and speed MAE/RMSE in physical units. Untrained policies are reported separately.
Use repeatable `--policy NAME` to select entrants when a shared registry has
artifacts whose plug-ins are not available in the current checkout.

### Multi-car benchmark

With the [team race simulator](https://github.com/DxMarch/inertia/tree/a4812115e4af9515267e83205a2176c4faf63e86)
in your checkout, add the optional race leaderboard:

```sh
mkdir -p data
uv run --group train python -m inertia.training --backend modal benchmark --format csv \
  --race-leaderboard data/races.csv --race-details data/races.json > data/solo.csv
```

The solo table still goes to stdout. Each entrant starts fourth against three
medium bots for three laps on each public circuit, with seeds 0 and 1. Modal
runs each artifact/circuit/seed separately. The race table ranks most scoring
finishes first, then fewest disqualifications, best average finishing position
(P5 for a DNF or DSQ in the four-car field), and lowest mean penalty-adjusted
finish time. Scoring finishes require a stop and two dry compounds. For
classified finishes that scored zero, `unscored_no_stop` counts those without
a stop and `unscored_after_stop` counts those that stopped without satisfying
the compound rule.
Individual results include raw and adjusted time, position, retirement,
track-limit, wall and contact strikes, and penalty seconds. The fifth strike
disqualifies a car; car contacts and the third track-limit breach add 5 s each.

The benchmark's NumPy camera defaults to the garage-style `Look.dataset()`.
Use `--race-look server` to reproduce the earlier benchmark's seeded server-style
look. The race CSV/Markdown includes a `race_look` column and race JSON records
the look on each job. Neither NumPy look reproduces the official camera,
and bot opponents and CPU inference timings do not reproduce portal race conditions.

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
