# Inertia

Team Inertia's AI driver for the Cognition Grand Prix (momenTUM hackathon): a
policy that drives from the onboard camera, speed, car state and opponent radar.
See [docs/CHALLENGE.md](docs/CHALLENGE.md) for the event format, rounds and race rules.

Based on the [contestant starter template](https://github.com/Zakee47/cognition-grand-prix-contestant-template)
at commit `f33ce53490f4aef418cb8ec6c62365c453a93b00` (see its
[original README](https://github.com/Zakee47/cognition-grand-prix-contestant-template/blob/f33ce53490f4aef418cb8ec6c62365c453a93b00/README.md)).

## Setup

This project uses [uv](https://docs.astral.sh/uv/). From the repository root:

```sh
uv sync                    # Python 3.12, numpy, plus ruff and mypy (dev group)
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
| `docs/` | [CHALLENGE.md](docs/CHALLENGE.md) (ours) and the template's guides, with links and setup commands adapted to this repo. |
| `tests/` | The template's unit tests (need the organizers' simulator, see below). |

The official runner imports `driver:Drive`, `inertia` and `participants`
directly from the repository root without installing anything, so there is no
`src/` folder and nothing may rely on the project being installed. Runtime
dependencies must already exist in the official image (Python 3.12, PyTorch
2.6.0, NumPy); the `train` group is for training only.

## The organizers' simulator

Most template modules and all template tests import `simulation.grand_prix.*`
from the organizers' scoring checkout (`Zakee47/cognition-grand-prix`). That
repository is private, so we can't run local laps, generate camera data or run
`check_submission` locally. The official servers provide `simulation` at run
time. Until we have access:

- train from the garage dataset, extracted to `data/gp-dataset/` (gitignored);
- evaluate offline on a held-out circuit;
- test on the track only in the 15-minute portal practice before each lock.

Mypy ignores the missing `simulation` package until we have it. Never add a
folder named `simulation/` at the repo root: it would shadow the real package
on the official servers.

## Submitting

Each round pins two exact commits in the [team garage](https://cognition-grand-prix.vercel.app/garage):

| Artifact | Repository root URL | Commit |
| --- | --- | --- |
| Source | `https://github.com/DxMarch/inertia` | Full 40-character SHA |
| Weights | `https://huggingface.co/brooom/inertia-weights` | Full 40-character SHA |

- Weights live only in the Hugging Face model repo, at its root. The driver
  loads a single checkpoint file from there. Limits: 100 MiB total, 25 MiB per
  file, 2,000 files. Never commit weights or datasets to GitHub.
- Upload one Hugging Face commit per trained model. Its message names the
  experiment and the GitHub SHA it was trained and tested with, because weights
  only work with code that knows their format.
- Experiments get their own GitHub branch; merge what proves itself into `main`.
