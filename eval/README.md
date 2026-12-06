# Evaluation tooling

Offline tools we used to choose each round's entry. None of this runs on the race server.
The historical experiments ran the source/weights pairs in [SUBMISSIONS.md](../docs/SUBMISSIONS.md) in
Daniel's race simulator (branch `devin/1796533325-race-simulator`, built on the organizers' public
`cognition-grand-prix-sim`) on Modal, one container per race.

| File | Used for | Report |
|---|---|---|
| `racesim_job.py` | Race the driver in the race sim on Modal (tracks, laps, bots, seeds, config overrides, forced retirements) | `reports/stall-fix.md` |
| `bench.py`, `bench/` | Benchmark harness: candidates vs bots (normal and hard) on public and held-out circuits; `racesim-bots.patch` adds bots, standing start and black flags to the sim | `reports/bench.md` |
| `adaptive_job.py` | Adaptive speed gain vs fixed gain under lenient and strict track limits | `reports/adaptive-gain.md` |
| `tyre_jobs.py`, `tyre_analyze.py` | Start compound × pit lap × second compound sweep, solo and with bots | `reports/tyre-strategy.md` |
| `extra_tracks_job.py`, `extra_tracks_pit.py` | Validate extra held-out circuits in the sim | `reports/extra-tracks.md` |
| `fullinfo/` | Full-information baseline (map-aware racing line + speed profile + pure pursuit) vs the vision driver | – |
| `reports/dagger-racelook.md` | DAgger iteration on race-camera frames (d3/d4) | – |

## Data not included

- **Extra circuits:** 20 layouts from the TUMFTM racetrack database
  (<https://github.com/TUMFTM/racetrack-database>, LGPL-3.0), scaled to the sim's car size. The
  layouts are not redistributed here. `extra_tracks_job.py` documents the conversion.
- **Training data:** the organizers' driving dataset (garage download) and our DAgger rollouts. See
  `docs/DATA.md` and `docs/TRAINING.md`.
- **Weights:** Hugging Face `crawall/inertia` (public). See `docs/SUBMISSIONS.md`.

Paths in these scripts assume the workspace layout (`$INERTIA_WORK` holding the sim checkout, data and
staged weights). They are kept as we ran them, not cleaned into a package or subject to Ruff.
