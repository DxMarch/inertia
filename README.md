# Inertia

Team Inertia's AI driver for the Cognition Grand Prix (momenTUM hackathon): a
policy that drives from the onboard camera, speed, car state and opponent radar.
See [docs/CHALLENGE.md](docs/CHALLENGE.md) for the event format, rounds and race rules.

Based on the [contestant starter template](https://github.com/Zakee47/cognition-grand-prix-contestant-template)
at commit `b03340c80fa4426d79a4a534d29c8717a916f951` (see its
[original README](https://github.com/Zakee47/cognition-grand-prix-contestant-template/blob/b03340c80fa4426d79a4a534d29c8717a916f951/README.md)).

## Setup

This project uses [uv](https://docs.astral.sh/uv/). From the repository root:

```sh
uv sync                    # Python 3.12, numpy, plus ruff, mypy and Modal (dev group)
uv sync --group train      # also install PyTorch 2.6.0 for training (CUDA 12.4 wheels on Linux)
uv run python -m participants.selftest
```

The selftest trains, saves, reloads and drives a toy checkpoint on the
template's toy track. It should print JSON with `"valid": true`.

## Checks

CI runs these on every push to `main` and every pull request, plus the selftest:

```sh
uv run ruff check .        # lint; add --fix to apply safe fixes
uv run ruff format .       # format
uv run mypy                # type-check inertia/ and driver.py
```

`participants/` is template code and is excluded from both tools.

## Layout

| Path | Contents |
| --- | --- |
| `driver.py` | Official entry point. Binds `Drive` to `inertia.driver.Driver`. |
| `inertia/` | Our code: `driver.py`, `perception/`, `strategy/`, `training/`, `tools/`. |
| `participants/` | The template's starter code, kept unchanged as reference. |
| `docs/` | Our docs, listed below. |
| `tests/` | The template's unit tests (3 of 5 need the private simulator). |

The official runner imports `driver:Drive`, `inertia` and `participants`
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
| [IDEAS.md](docs/IDEAS.md) | Parked ideas (e.g. Godot-rendered training data) and when to revisit them |

## Local simulator

The organizers' public simulator (`cognition-grand-prix-sim`, pinned in the
`dev` group) provides `simulation.grand_prix.*` locally and runs solo laps on
the four public circuits:

```sh
uv run gp-sim lap --track spielberg --policy . --weights-dir <weights folder>
uv run gp-sim lap --track spa --policy . --entry-point participants.cv_planner:Driver
```

It prints a JSON summary and exits zero only on a valid lap. Differences from
the competition:

- The camera is a CPU renderer with a different look from the competition's
  Godot camera (see [DATA.md](docs/DATA.md#cameras)). It is 160×120 instead of
  320×240; we average Godot frames down 2× so the model input is always 160×120.
- No pit stops, tyres or opponents; solo laps only.
- Local lap times are not competition results. Portal practice is still the
  official check before each lock.

The full simulator stays private because it holds the hidden tracks, so the
template modules for data generation, submission checks and the runner (and 3
of the 5 template tests) still can't run. Never add a folder named
`simulation/` at the repo root: it would shadow the real package on the
official servers.
