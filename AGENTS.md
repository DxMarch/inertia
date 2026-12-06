# Agent instructions

Team inertia's AI driver for the Cognition Grand Prix. Read
[docs/CHALLENGE.md](docs/CHALLENGE.md) for the event format and [docs/DRIVER.md](docs/DRIVER.md)
for the policy contract.

## Changing this file

Suggest additions to this file when a discussion settles something worth
keeping, but never edit it without the team's explicit approval.

## Environment

- Use uv: `uv sync` for runtime deps, `uv sync --group train` for PyTorch.
  Run everything with `uv run`. Don't use pip, venv or requirements.txt.
- Python 3.12 and PyTorch 2.6.0 match the official worker image. Don't change
  these pins without a reason.
- We run our own simulator, not the organizers' package. `inertia/racesim/base/`
  is our copy of their public practice sim (cognition-grand-prix-sim, F1TENTH
  physics, maps, run-off); keep it close to the original and its licences in
  `licenses/`. Solo laps:
  `uv run python -m inertia.racesim.base lap --track <circuit> --policy . --weights-dir <dir>`.
- Races: `uv run python -m inertia.racesim` (see docs/RACESIM.md) races our car
  alone with tyres, pits, strikes, the deadline, qualifying and the server's
  320×240 Godot camera (`--renderer godot`, Godot 4.6.3 as the organizers pin).
  Opponents and multi-car mechanics (radar, slipstream, contact, grid) live on the
  `devin/1796536992-race-bots` branch. Keep the driving identical to the base
  physics and label anything not confirmed by the organizers as an assumption.
  Portal practice is still the official check. Model input is always 160×120:
  average Godot's 320×240 frames down 2×.
- Race-time code imports the policy types from `inertia.contract` (the runner's
  `simulation.grand_prix.policy` when present, our copy otherwise). Never create
  a `simulation/` folder at the repo root.
- There is no team GPU. Train on Modal for now (each member has credits on
  their own workspace), but keep training code runnable on a local GPU too.

## Repository layout

- `driver.py` is the official entry point and must bind `Drive` by name.
- Our code lives in `inertia/` (`perception/`, `strategy/`, `training/`).
- The contestant template is inspiration only, not a base we keep in sync.
  Code adapted from it starts with a comment linking the original file; change
  it freely.
- The runner imports from the repo root without installing anything: no
  `src/` layout, and nothing may rely on the project being installed.
- Race-time code must never import from `inertia/training/`.
- Tests in `tests/` mirror `inertia/`: `inertia/strategy/tyre_strategy.py` is
  tested in `tests/strategy/test_tyre_strategy.py`. Every test folder needs an
  `__init__.py` so `unittest` discovers it.

## Checks

- Before committing, run `uv run ruff check .`, `uv run ruff format .` and
  `uv run mypy`. CI runs the same checks plus the unit tests and a local
  Spielberg lap.

## Docs

- Docs describe this repo and how we work. For the organizers' rules and
  contract, link to their repos at a pinned commit instead of copying them.
- Keep docs concise and current: when a change affects documented behaviour,
  update the docs in the same commit.

## Upstream changes

- The README records the template commit we last checked, and `pyproject.toml`
  pins the simulator. At the start of a substantial task, compare both with
  `git ls-remote <repo> HEAD`. If either changed, summarise changes to rules,
  the policy contract or the simulator and propose updates; don't adopt them
  without approval.

## Submission constraints

- The policy runs offline: no network, no environment variables, no secrets.
  `load(weights_dir)` may read only files inside `weights_dir`.
- Startup (import, construct, `load`) must finish within 10 s for preflight and
  15 s for practice, qualifying and the race.
- Each action must return within 50 ms wall-clock in the race (100 ms in
  practice and qualifying), including transport. In the race all cars share one
  H100, so leave plenty of headroom and measure latency with traffic.
- Runtime dependencies must already exist in the official image (Python 3.12,
  PyTorch 2.6.0, NumPy). Don't add new runtime packages.
- Every car must make at least one pit stop and use two dry compounds, or it
  scores zero. Never remove or weaken the forced pit stop.
- Rounds 5 and 6 are on hidden circuits. Don't hardcode track names, layouts or
  lap-specific behaviour; the driver must generalise from the camera.

## Data and weights

- Weights go to the Hugging Face model repo, never to GitHub. Keep datasets,
  checkpoints (`*.npz`, `*.pt`, `*.safetensors`) and run outputs out of git.
- GitHub and Hugging Face trees are each limited to 100 MiB total, 25 MiB per
  file and 2,000 files.
- Submissions pin full 40-character commit SHAs for both repos.

## Git

- Don't push or commit without being asked.
