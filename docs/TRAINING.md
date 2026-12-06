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

### Compare the combined policies

Once their artifacts are published to the same registry, load all four plug-ins
in one benchmark. This includes both classical presets, imitation, learned
perception and lap memory alongside the factory's two reference policies.

```sh
uv run --group train python -m inertia.training \
  --plugin inertia.training.cv_planner_policy \
  --plugin inertia.training.e2e_factory \
  --plugin inertia.training.learned_plugin \
  --plugin inertia.training.lap_memory_plugin \
  benchmark --format csv --lap-details data/solo-laps.json
```

The single-lap leaderboard cannot measure the effect of lap memory; see the
[two-lap comparison](LEARNED_PERCEPTION.md#lap-memory-policy) for that.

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

Solo laps do not exercise race traffic, tyres or pit strategy, and their
CPU-rendered camera differs from the official race view.

### Classical planner tuning

```sh
uv run python -m inertia.training.tune_cv_planner --run-dir runs/cv-planner-42
```

The search uses available CPU cores, capped at one worker per 2 GiB of
available memory by default. It samples 16 parameter sets, then draws 8 local
samples around the best. On Spielberg, Silverstone
and Spa, it ranks clean completions first, then total lap time. The four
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
