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
`train` runs on a Modal L4 GPU with 16 CPUs by default; pass `--gpu A10G` (or another
Modal GPU type) after the policy to change it. Simulator rollouts run on the CPUs.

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
[DRIVER.md](DRIVER.md#camera-cnn-weights-for-local-tooling)), drive local laps, then publish as in
[SUBMITTING.md](SUBMITTING.md).

### Compare the combined policies

Once their artifacts are published to the same registry, load the plug-ins
in one benchmark. This includes both classical presets, imitation, learned
perception, lap memory and learned residual PPO alongside the factory's two
reference policies.

```sh
uv run --group train python -m inertia.training \
  --plugin inertia.training.cv_planner_policy \
  --plugin inertia.training.e2e_factory \
  --plugin inertia.training.learned_plugin \
  --plugin inertia.training.lap_memory_plugin \
  --plugin inertia.training.learned_ppo \
  benchmark --format csv --lap-details data/solo-laps.json
```

The single-lap leaderboard cannot measure the effect of lap memory; see the
[two-lap comparison](LEARNED_PERCEPTION.md#lap-memory-policy) for that.

### Compare Casimir's GP3 submission

For a local benchmark, register `casimir-gp3` from Casimir's
[unmodified checkout](https://github.com/DxMarch/inertia/tree/9f161db5114bfaa2c080b7002495b6edb5ee3d36)
and the [pinned Hugging Face weights](https://huggingface.co/crawall/inertia/tree/f783f86fa86e2604ae06ac6351ff4ec193cc9315).
Run these from the factory checkout; the two destinations must be new directories:

```sh
git worktree add --detach ../inertia-casimir 9f161db5114bfaa2c080b7002495b6edb5ee3d36
uvx --from huggingface_hub hf download crawall/inertia \
  --revision f783f86fa86e2604ae06ac6351ff4ec193cc9315 --local-dir data/casimir-weights
uv run python -m inertia.training.casimir_policy \
  --checkout ../inertia-casimir --weights data/casimir-weights
uv run --group train python -m inertia.training \
  --plugin inertia.training.casimir_policy \
  --plugin inertia.training.learned_plugin --plugin inertia.training.learned_ppo \
  benchmark --race --cutoff 450 \
  --policy casimir-gp3 --policy learned-perception --policy learned-residual-ppo
```

The factory verifies the checkpoint and config hashes when importing them and
uses the local worktree when benchmarking. The factory instance disables the
practice-only camera probe so replay and solo laps measure driving actions;
race behavior is unchanged. Keep the worktree at that path (or
register again in a new registry); this external policy is not available on the
Modal backend or through the submission selector. The other two policies need
artifacts already staged in the same registry.

### Garage imitation and PPO

Install the train group (`uv sync --group train`). The plug-in exposes
`garage-multicar-bc` (behaviour cloning alone) and `garage-multicar-ppo` (the same warm start,
followed by PPO). Both use camera and speed, retain the existing rule-based
starting tyres and pit requests, and leave the default submission driver
unchanged. The actor pools camera pixels spatially and PPO learns from live
opponent radar (not available in the garage data). Steering and speed are
bounded to ±0.4 rad and 0–8 m/s.

```sh
uv run python -m inertia.training --backend modal --plugin inertia.training.garage_ppo train garage-multicar-bc --gpu T4
uv run python -m inertia.training --backend modal --plugin inertia.training.garage_ppo train garage-multicar-ppo --gpu T4
uv run python -m inertia.training --backend modal --plugin inertia.training.garage_ppo benchmark --race \
    --policy mean --policy speed-linear --policy garage-multicar-bc --policy garage-multicar-ppo \
    --lap-details data/garage-races.json
```

For a local run, drop `--backend modal` and `--gpu T4`; the trainer uses CUDA
when available and reads from the local garage dataset. Modal saves the actor
and rollout metadata to the versioned model registry, not to Git.

PPO verifies the race simulator source/assets against
[`rl-sim-botai-2026-12-06`](https://github.com/DxMarch/inertia/tree/rl-sim-botai-2026-12-06)
(`d2c29d7db6a6e9a5498a56855fc9150a300d3e3b`, Sofia's bot AI) before training. It runs four
updates on six circuits (Zandvoort remains held out), using the NumPy renderer
in three-lap races against three bots with a lap-two pit window.
Reward favors progress per tick, penalizes time, off-track driving, strikes,
sporting time penalties and fifth-strike disqualification, and rewards scoring
a finish. The actor is not credited for server-controlled pit-lane steps.
The artifact's `training.json` records the simulator pin and each race result.

#### Residual PPO curriculum

`garage-residual-ppo` reuses the garage-trained encoder and starts with a
zero-output actor over a white-line camera planner with radar-based following
distance. PPO learns bounded steering and speed corrections; the planner still
caps following speed and the existing tyre strategy requests pit stops. The
curriculum cycles through the public training circuits: three two-lap races
against one bot, then nine three-lap races against three bots.
Training races use a lap-two pit window. Zandvoort stays held out. After
updates 3, 9 and 12, deterministic driving on the unaugmented race camera on the
training circuits selects the checkpoint with the most scoring finishes and then
fewest strikes against three bots, followed by solo laps and traffic progress.
Rollouts and checkpoint selection use racesim's NumPy `Look.dataset()` preset.
Rollouts add seeded brightness, contrast and small
pixel shifts on the actor input. The camera planner sees the original frame.
The simulator pin is the `SIM_TAG, SIM_COMMIT, SIM_DIGEST` tuple in
`inertia/training/simulator.py`; the digest must match the tagged simulator
files in the training checkout. The trainer writes the latest weights and
race metrics after each update, and the Modal factory publishes the selected
weights when training returns. The submission entry point is unchanged.
Pass `--resume-actor /path/to/actor.pt` to initialize from a previous residual
PPO checkpoint instead of warm-starting from the garage dataset.

```sh
uv run python -m inertia.training --backend modal --plugin inertia.training.garage_ppo train garage-residual-ppo --gpu T4
uv run python -m inertia.training --backend modal --plugin inertia.training.garage_ppo benchmark --race \
    --policy garage-residual-ppo --policy garage-multicar-bc --cutoff 450 \
    --lap-details data/residual-races.json
```

#### Residual PPO over PR #17

`learned-residual-ppo` freezes PR #17's learned perception driver and uses its
unaugmented action and pit decision as the base. The garage-warm-started actor
begins at zero correction. PPO penalizes squared normalized mean corrections,
and the applied deltas never exceed 0.012 rad or 0.25 m/s. Only the actor's
rollout inputs receive the residual brightness, contrast and pixel-shift
augmentation.

Each of 40 updates runs 12 three-lap rollout races in parallel (one CPU process
each, grid slots 1–4) against three bot-AI opponents on the NumPy dataset look;
the PPO update runs on the GPU. Every 5 updates, checkpoints
are compared with the exact teacher artifact on Spielberg, Spa and Silverstone
at seeds 12, 23 and 34; Zandvoort stays out of rollout training and selection.
Selection is safety first: a candidate may not add disqualifications or lose
scoring finishes, and must have fewer at-fault contacts plus strikes, or the same
and a faster scoring time. If none qualifies, the published `weights/` directory
contains only the teacher. `challenger/actor.pt` is kept separately for
benchmarking, not selected automatically. See `training.json` for the teacher
identity, validation totals and per-race simulator pin.

```sh
uv run python -m inertia.training --backend modal --plugin inertia.training.learned_ppo train learned-residual-ppo
```

For local training or a Modal workspace without the teacher registered, pass
`--learned-base /path/to/learned-perception.pt` from
`learned-perception/20261206-0938-learned-v2` in the model registry. Modal stages
the supplied checkpoint for this run; the trainer verifies its digest.

##### Stage the update-6 challenger

Fetch the full artifact from Modal's `inertia-model-registry` volume. Copy the
frozen teacher and the actor from `challenger/` (not the factory's default
`weights/actor.pt`) into a fresh staging directory outside the source tree:

```sh
artifact="$HOME/inertia-ppo-update6-artifact"
weights="$HOME/inertia-ppo-update6-weights"
uv run python -m inertia.training --backend modal fetch \
  learned-residual-ppo 20261206-130416-a516c2a938d9 "$artifact"
mkdir "$weights"
cp "$artifact/weights/learned-perception.pt" "$weights/"
cp "$artifact/challenger/actor.pt" "$weights/"
printf '%s\n' learned-residual-ppo > "$weights/policy.txt"
```

Stage those three files in the weights repository; do not commit them to the
source repository. The optional policy applies the actor's corrections to
steering and speed and keeps learned perception's tyre and pit decisions.
Without the explicit selector, the staged teacher still selects ordinary
learned perception.

## Evaluation

Evaluate offline on Zandvoort, then drive local laps with our simulator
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

Solo laps do not exercise race traffic, tyres or pit strategy, and their
CPU-rendered camera differs from the official race view.

### Multi-car benchmark

With the team race simulator included in this branch, add the optional race
leaderboard:

```sh
mkdir -p data
uv run --group train python -m inertia.training --backend modal benchmark --format csv \
  --race-leaderboard data/races.csv --race-details data/races.json > data/solo.csv
```

The solo table still goes to stdout. Each entrant starts fourth against three
bots for three laps on each public circuit, with seeds 0 and 1. Modal
runs each artifact/circuit/seed separately. The race table ranks most scoring
finishes first, then fewest disqualifications, best average finishing position
(P5 for a DNF or DSQ in the four-car field), and lowest mean penalty-adjusted
finish time. Scoring finishes require a stop and two dry compounds. For
classified finishes that scored zero, `unscored_no_stop` counts those without
a stop and `unscored_after_stop` counts those that stopped without satisfying
the compound rule.
Individual results include raw and adjusted time, position, retirement,
track-limit and wall strikes, at-fault contacts, and penalty seconds. The fifth
track-limit or wall strike or the third at-fault contact black-flags a car; each
at-fault contact and the third track-limit breach add 5 s.

The benchmark's NumPy camera defaults to the garage-style `Look.dataset()`.
Use `--race-look server` to reproduce the earlier benchmark's seeded server-style
look. The race CSV/Markdown includes a `race_look` column and race JSON records
the look on each job. Neither NumPy look reproduces the official camera,
and bot opponents and CPU inference timings do not reproduce portal race conditions.

To reproduce the PPO comparison protocol from PR #21 instead, use
`benchmark --race`. It verifies the simulator pin, runs one three-lap
dataset-look race per public circuit with three bots, and writes the
race-only table to stdout. It ranks scoring finishes first, then total adjusted
time for a perfect result; otherwise it compares finishes, progress,
disqualifications and strikes before offline error. In this mode
`--lap-details` writes the raw race records.

### Classical planner tuning

```sh
uv run python -m inertia.training.tune_cv_planner --run-dir runs/cv-planner-42
```

The search uses available CPU cores, capped at one worker per 2 GiB of
available memory by default. It samples 16 parameter sets, then draws 8 local
samples around the best. On Spielberg, Silverstone and Spa, it ranks clean
completions first, then total lap time. The four
fastest clean candidates are stress-tested at higher speed and lateral
acceleration limits with a different camera seed. The selected candidate and
the reference then run on all four circuits, including Zandvoort, with a
fresh camera seed. See [DATA.md](DATA.md#local-laps) for the measured results.

The gitignored `results.json` records each lap and the adoption decision.
`PlannerParams()` preserves the untuned reference; `Driver()` uses the tuned
`DEFAULT_PARAMS`. To rank both presets alongside other policies, publish
their fixed parameters to the model registry (no search is run here):

```sh
uv run python -m inertia.training --plugin inertia.training.cv_planner_policy train cv-planner-untuned
uv run python -m inertia.training --plugin inertia.training.cv_planner_policy train cv-planner-tuned
uv run python -m inertia.training --plugin inertia.training.cv_planner_policy benchmark
```

## Simulator tools

Training-only tools in `inertia/training/` that run the NumPy camera CNN driver
(or a privileged map expert) in the public simulator's physics. They keep local state outside git:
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

`run_laps` uses the CNN entry point when the archived source has it and the
staged weights are for the CNN only. Otherwise it uses `driver:Drive`; pass
`--entry-point` to override this choice. CNN laps disable the practice probe in
a temporary copy of the weights and config so all timed actions are driving actions.

The rollout tools switch the practice probe off, since rollouts use the `practice` phase.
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
