# Inertia

Team Inertia's AI driver for the Cognition Grand Prix (momenTUM hackathon): a
policy that drives from the onboard camera, speed, car state and opponent radar.
See [docs/CHALLENGE.md](docs/CHALLENGE.md) for the event format, rounds and race rules.

The organizers' [contestant template](https://github.com/Zakee47/cognition-grand-prix-contestant-template)
is inspiration only; we last checked it at commit
`b03340c80fa4426d79a4a534d29c8717a916f951`.

## Setup

This project uses [uv](https://docs.astral.sh/uv/). From the repository root:

```sh
uv sync                    # Python 3.12, numpy, plus ruff, mypy and Modal (dev group)
uv sync --group train      # also install PyTorch 2.6.0 for training (CUDA 12.4 wheels on Linux)
uv run python -m inertia.sim godot-install
uv run python -m inertia.sim lap --track spielberg --style dataset
```

The last two commands install Godot once and drive one solo lap of our
`driver:Drive` in our simulator. The lap should print JSON with `"valid": true`.
Without a display, Godot runs under `xvfb-run` (`apt-get install xvfb`).

## Checks

CI runs these on every push to `main` and every pull request, plus a Spielberg lap
in our simulator:

```sh
uv run ruff check .        # lint; add --fix to apply safe fixes
uv run ruff format .       # format
uv run mypy                # type-check inertia/ and driver.py
uv run python -m unittest  # unit tests in tests/
```

## Layout

| Path | Contents |
| --- | --- |
| `driver.py` | Official entry point. Binds `Drive` to `inertia.driver.Driver`. |
| `inertia/` | Our code: `driver.py`, `perception/`, `strategy/`, `training/`, and `sim/` (our simulator, development only). |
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
| [SIMULATOR.md](docs/SIMULATOR.md) | Our simulator: Godot camera, race with tyres, pits and damage, procedural circuits, teacher |
| [IDEAS.md](docs/IDEAS.md) | Candidate approaches and parked ideas (e.g. Godot-rendered training data) |

## Simulator

`python -m inertia.sim` is our recreation of the organizers' private race
server: the race server's Godot 4.6.3 onboard camera, solo laps on the four
public circuits and procedural ones, and solo races with tyres, a pit lane and
damage (see [SIMULATOR.md](docs/SIMULATOR.md)):

```sh
uv run python -m inertia.sim lap --track spa --size 320x240 --weights-dir <weights folder>
uv run python -m inertia.sim race --track spielberg --laps 4 --video race.mp4
uv run python -m inertia.sim lap --track spa --entry-point inertia.perception.cv_planner:Driver
```

It builds on the organizers' public simulator
([`cognition-grand-prix-sim`](https://github.com/Zakee47/cognition-grand-prix-sim),
pinned in the `dev` group), which we use only as a library: f1tenth physics,
the public circuits, runoff surfaces and the policy types the official runner
also provides as `simulation.grand_prix.*`. We don't use its `gp-sim lap`
command. Its CPU camera, which looks nothing like the race, survives only as our
`--camera cpu` option for fast bulk data and unit tests.

Local results are not competition results: no opponents yet, and the pit lane,
damage and the `race` style's scenery are our guesses. Portal practice is still
the official check before each lock.

The organizers' full simulator stays private because it holds the hidden tracks. Never add a folder named
`simulation/` at the repo root: it would shadow the real package on the
official servers.
