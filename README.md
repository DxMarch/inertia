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
uv run gp-sim lap --track spielberg --policy .
```

The last command drives one solo lap of our `driver:Drive` in the local
simulator. It should print JSON with `"valid": true`.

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
| `driver.py` | Official entry point. Binds `Drive` to `inertia.driver.Driver`. |
| `inertia/` | Our code: `driver.py`, `perception/`, `racing_line/`, `strategy/`, `training/`. |
| `docs/` | Our docs, listed below. |
| `tests/` | Unit tests, laid out like `inertia/` (each folder needs an `__init__.py`). |

Code adapted from the template starts with a comment linking the original file.
`inertia/racing_line/tracks/` holds the public circuits' centrelines, copied
unchanged from the pinned simulator.

## Racing line (experiment)

On the four public circuits the driver follows a precomputed racing line
instead of steering from the camera alone (`inertia/racing_line/`):

- **Line:** a minimum-curvature path inside the track edges (0.36 m margin) and a
  speed profile from its curvature (5.6 m/s² lateral, 4.0 m/s² braking, 7.8 m/s cap).
- **Where are we:** the observation has no position, so we track the pose on the
  map: odometry from speed and our own steering, corrected every tick by fitting
  the road seen by the camera to the map's road (an EKF over forward, lateral and yaw).
- **Which circuit:** from `race_info['track_length_m']` when the runner calls
  `choose_starting_tyre` (several grid offsets, and both Spielberg and Zandvoort,
  whose lengths differ by 0.6%, are tried); otherwise every known map is tracked from
  the start and the one that keeps matching the camera wins after a few seconds.
- **Fallback:** on unknown circuits, before the circuit is identified, or when
  the pose is too uncertain, `cv_planner` drives.

This hardcodes the public circuits on purpose: rounds 1–4 run on them. Rounds 5
and 6 fall back to the camera planner.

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
| [IDEAS.md](docs/IDEAS.md) | Candidate approaches and parked ideas (e.g. Godot-rendered training data) |

## Local simulator

The organizers' public simulator (`cognition-grand-prix-sim`, pinned in the
`dev` group) provides `simulation.grand_prix.*` locally and runs solo laps on
the four public circuits:

```sh
uv run gp-sim lap --track spielberg --policy . --weights-dir <weights folder>
uv run gp-sim lap --track spa --policy . --entry-point inertia.perception.cv_planner:Driver
```

It prints a JSON summary and exits zero only on a valid lap. Differences from
the competition:

- The camera is a CPU renderer with a different look from the competition's
  Godot camera (see [DATA.md](docs/DATA.md#cameras)). It is 160×120 instead of
  320×240; we average Godot frames down 2× so the model input is always 160×120.
- No pit stops, tyres or opponents; solo laps only.
- Local lap times are not competition results. Portal practice is still the
  official check before each lock.

The full simulator stays private because it holds the hidden tracks. Never add a folder named
`simulation/` at the repo root: it would shadow the real package on the
official servers.
