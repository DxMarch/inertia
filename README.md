# Inertia

Team Inertia's AI driver for the Cognition Grand Prix (momenTUM hackathon): a
policy that drives from the onboard camera, speed, car state and opponent radar.
See [docs/CHALLENGE.md](docs/CHALLENGE.md) for the event format, rounds and race rules.

The organizers' [contestant template](https://github.com/Zakee47/cognition-grand-prix-contestant-template)
is inspiration only; we last checked it at commit
`2e364bbd32500f60cd3b542bd6ce4cfd17fde282`.

## Setup

This project uses [uv](https://docs.astral.sh/uv/). From the repository root:

```sh
uv sync                    # Python 3.12, numpy, plus ruff, mypy and Modal (dev group)
uv sync --group train      # also install PyTorch 2.6.0 for training (CUDA 12.4 wheels on Linux)
uv run gp-sim lap --track spielberg --policy .
```

The last command drives one solo lap of our `driver:Drive` in the local
simulator. It should print JSON with `"valid": true`. To test a learned policy,
pass its weights folder as described in [DRIVER.md](docs/DRIVER.md#select-a-policy).

## Checks

CI runs these on every push to `main` and every pull request, plus a Spielberg lap:

```sh
uv run ruff check .        # lint; add --fix to apply safe fixes
uv run ruff format .       # format
uv run mypy                # type-check inertia/ and driver.py
uv run python -m unittest  # unit tests in tests/
```

## Layout

| Path | Contents |
| --- | --- |
| `driver.py` | Official entry point. Selects the staged policy. |
| `inertia/` | Our code: `driver.py`, `perception/`, `policy/` (the camera CNN), `strategy/`, `training/`. |
| `docs/` | Our docs, listed below. |
| `tests/` | Unit tests, laid out like `inertia/` (each folder needs an `__init__.py`). |

Code adapted from the template starts with a comment linking the original file.

The official runner imports `driver:Drive` and `inertia`
directly from the repository root without installing anything, so there is no
`src/` folder and nothing may rely on the project being installed. Runtime
dependencies must already exist in the official image (Python 3.12, PyTorch
2.6.0, NumPy); the `train` group is for training only.

## Docs

| Doc | Contents |
| --- | --- |
| [CHALLENGE.md](docs/CHALLENGE.md) | Rounds, rules, pit stops, what we have to work with |
| [DRIVER.md](docs/DRIVER.md) | How the runner calls our driver: observation, action, time limits |
| [DATA.md](docs/DATA.md) | Data observations: cameras, resolution, sky crop, label caveats, local laps |
| [TRAINING.md](docs/TRAINING.md) | The dataset release, shards and split, and training compute (Modal or local GPU) |
| [SUBMITTING.md](docs/SUBMITTING.md) | Pinning both repos, weights versioning, round checklist |
| [MODELS.md](docs/MODELS.md) | Every trained model with its code and weights SHAs |
| [RACESIM.md](docs/RACESIM.md) | Local solo races with tyres, pits, race rules and the Godot camera |
| [IDEAS.md](docs/IDEAS.md) | Candidate approaches and parked ideas (e.g. Godot-rendered training data) |

## Local simulator

The organizers' public simulator,
[cognition-grand-prix-sim](https://github.com/Zakee47/cognition-grand-prix-sim) (pinned in the
`dev` group), provides `simulation.grand_prix.*` locally, and `inertia.racesim` builds our race
simulator on it. Solo laps on the four public circuits:

```sh
uv run gp-sim lap --track spielberg --policy . --weights-dir <weights folder>
```

It prints a JSON summary and exits zero only on a valid lap. Differences from
the competition:

- The camera is a CPU renderer with a different look from the competition's
  Godot camera (see [DATA.md](docs/DATA.md#cameras)). It is 160×120 instead of
  320×240; we average Godot frames down 2× so the model input is always 160×120.
- No pit stops, tyres or opponents; solo laps only.
- Local lap times are not competition results.
- For races with tyres, pits, race rules and the Godot camera, use
  `uv run python -m inertia.racesim` (see [RACESIM.md](docs/RACESIM.md)). Portal practice is still the
  official check before each lock.

The organizers' full race simulator stays private because it holds the hidden tracks. The race
runner provides its `simulation.grand_prix.policy`, and race-time code imports the policy types
from it. Never add
a folder named `simulation/` at the repo root: it would shadow the real package on the official
servers.

## Model factory and policy leaderboard

Train the two reference policies on the garage dataset, then compare their
closed-loop solo laps on all four public circuits and their offline error on
held-out Zandvoort:

```sh
uv run python -m inertia.training train mean
uv run python -m inertia.training train speed-linear
uv run python -m inertia.training benchmark --lap-details data/solo-laps.json
```

Add `--backend modal` before a subcommand to use the private Modal dataset and
model volumes. See [Training](docs/TRAINING.md#model-factory) for the plug-in
interface, model downloads and what the leaderboard measures.
