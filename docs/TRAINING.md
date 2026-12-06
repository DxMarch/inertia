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

Jobs mount the volume and read `gp-dataset/manifest.json` and `gp-dataset/shards/`
inside it.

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
[`rl-sim-multicar-2026-12-06-v5`](https://github.com/DxMarch/inertia/tree/rl-sim-multicar-2026-12-06-v5)
(`0465daf8461033d2e48522de726c1a49a482201c`) before training. It runs four
updates on six circuits (Zandvoort remains held out), using the NumPy renderer
in three-lap races against three medium bots with a lap-two pit window.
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
against one easy bot, then nine three-lap races against three medium bots.
Training races use a lap-two pit window. Zandvoort stays held out. After
updates 3, 9 and 12, deterministic driving on the unaugmented race camera on the
training circuits selects the checkpoint with the most scoring finishes and then
fewest strikes against three medium bots, followed by solo laps and traffic progress.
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

Rollouts use three medium opponents and the v5 NumPy dataset look. Checkpoints
are compared with the exact teacher artifact on Spielberg, Spa and Silverstone
at seeds 12, 23 and 34; Zandvoort stays out of rollout training and selection.
A candidate must match or improve the teacher's scoring finishes **and** have
strictly fewer strikes. If none qualifies, the published `weights/` directory
contains only the teacher. `challenger/actor.pt` is kept separately for
benchmarking, not selected automatically. See `training.json` for the teacher
identity, validation totals and per-race simulator pin.

```sh
uv run python -m inertia.training --backend modal --plugin inertia.training.learned_ppo train learned-residual-ppo --gpu T4
```

For local training or a Modal workspace without the teacher registered, pass
`--learned-base /path/to/learned-perception.pt` from
`learned-perception/20261206-0938-learned-v2` in the model registry. Modal stages
the supplied checkpoint for this run; the trainer verifies its digest.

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
CPU-rendered camera differs from the official race view. Use `benchmark --race`
for three-lap NumPy races with the `Look.dataset()` preset and three medium bots, starting at the back, on the
same four circuits. The race board prioritizes scoring finishes (which require
a stop and two dry compounds), then total adjusted time for a perfect result;
otherwise it compares finishes, progress, disqualifications and strikes before
offline error. It reports combined contact/wall strikes as supplied by the
tagged simulator. Local race results still do not validate official Godot
practice or race readiness.
