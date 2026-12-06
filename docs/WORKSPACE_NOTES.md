# Casimir's workspace notes

> Copy of the `CLAUDE.md` from Casimir's workspace (the folder around this repo, with data, the race
> simulator checkout, staged weights and MLflow). It is the running log of the rules, constraints and
> decisions behind our entries, kept as it was during the event. Paths refer to that workspace, not to
> this repo. Experiment reports: `eval/reports/`. Every official entry: `docs/SUBMISSIONS.md`.
# inertia: Cognition Grand Prix entry (momenTUM hackathon)

Build an AI driver that sees the track through its car's camera and drives it. Drivers
race each other over six Grands Prix; points add up to a championship.

This folder is its own git repo (workspace: notes, tooling snapshot, stubs, this file; local-only, no remote).
The code repo `inertia/` and the starter `template/` are **submodules**; `inertia-model/` and `inertia-blasfix/` are
extra worktrees of `inertia` (gitignored here). Data/run dirs (`dataset/`, `mlflow/`, `weights_*`, ...) are gitignored.
Committing workspace changes (notes, CLAUDE.md, tools) in this top-level repo is fine; `inertia/` follows its own `AGENTS.md`.
Remotes: `origin` = `DxMarch/inertia` (main repo), `fork` = `crawallw/inertia`. Push branches to
`fork` and open PRs against `origin`'s `main`.

## Links

- Starter template: https://github.com/Zakee47/cognition-grand-prix-contestant-template
- Portal: https://cognition-grand-prix.vercel.app
- Team garage (submit, dataset download, telemetry): https://cognition-grand-prix.vercel.app/garage
- Timetable: https://cognition-grand-prix.vercel.app/#schedule

## Schedule

The event is the weekend of 2026-12-05/06; all times are San Francisco time.

- First practice opens Saturday 6pm (from the organizer's Saturday 14:00 message).
- The final round locks Sunday 1pm, when hacking ends. The final race runs live in the last pitch slot.
- Check the timetable for the other round deadlines; the portal can shift them.

## Tracks

- Rounds 1–4: Austrian (Spielberg), British (Silverstone), Belgian (Spa), Dutch (Zandvoort). Covered by the training data.
- Rounds 5–6: two hidden circuits, no practice preview. **The driver must generalise, not memorise laps.**
- The expanded dataset holds out Zandvoort; keep whole circuits held out when evaluating.

## Each round

1. Practice opens 15 min before the lock. Car runs alone on its own H100 with full telemetry
   (speed, inputs, tyre wear, damage, pit stops). Attempts have a 130 s simulated cutoff.
2. Submissions lock at the deadline. One submission per round (the template says pins can be
   replaced during the practice window; the latest entry locks).
3. Qualifying: each car alone, timed lap sets the grid.
4. Race: all cars together on one shared clock.
5. Results and highlights on the portal.

## Race rules

- At least one pit stop is mandatory, or the car scores zero. The template adds that mandatory-pit
  races need **two different dry compounds** (soft / medium / hard) — satisfy both.
- Tyres wear and contact damages the car, so strategy matters.
- Slipstream helps on straights; dirty air costs cornering grip.
- Going off track gives penalties.
- Default Elite race: 10 laps, pit window laps 2–9.

## Submission

- Source: GitHub repo root URL + full 40-char commit SHA.
- Weights: Hugging Face **model** repo root URL + full 40-char commit SHA (not gated).
- Exactly those commits are run. The organizer brief says the GitHub repo is public; the
  template says private is OK if organizers have access. Follow the brief.
- Limits per tree: 100 MiB total, 25 MiB per file, 2,000 files. No weights, data or secrets in the source repo.
- Entry point is `driver:Drive` (no override). Define or re-export `Drive` by name in `driver.py`.

## Runtime contract

- Worker: Python 3.12, PyTorch 2.6.0 (cu124), **offline**, no env vars or secrets. Load weights
  only from `weights_dir`; no `torch.hub`, HF downloads or URLs.
- Startup (import + construct + `load(weights_dir)`) within 15 s (preflight: 10 s). Warm up the model in `load`.
- **Action deadline: 50 ms per step** including transport and decoding, or the car misses the step.
  (Template: 100 ms in practice/qualifying, but design for 50 ms.)
- GPU: brief says every official run gets its own H100 80GB. The template says race policies
  share one H100. Unresolved, so leave latency headroom.
- `Drive` is instantiated with no args; optional `load(weights_dir)`; `drive(obs) -> Action`;
  optional `choose_starting_tyre(race_info) -> "soft"|"medium"|"hard"`.

Observation (types from `simulation.grand_prix.policy`):

- `frame` (240×320×3 uint8 RGB), `previous_frame` (may be None), `speed_mps`, `tick`, `phase`
- `opponents`: four nearest-car radar slots, check each `valid` mask
- Optional: `car_state` (damage, tyre wear/compound, track-limit strikes), `tyre_wear`,
  `situation` (position, lap, total_laps, gaps, grip, pit_window_open, pit_status,
  mandatory_stop_served, compounds_used, ...)

Action: `Action(steering_rad, target_speed_mps, pit_request=False, pit_compound=None)`;
both numbers finite, speed ≥ 0, positive steering is left.

## Starter template

- `driver.py` → `participants/worker_policy.py`, which loads exactly one of
  `grand-prix.weights.npz`, `rookie.weights.npz`, `track.weights.npz`, `toy.weights.json`.
- `participants/tyre_strategy.py`: pit/compound reference. `participants/gpu_train.py`,
  `pretrained_train.py` (ResNet-18), `distill/`: training paths.
- Docs: `SUBMISSION.md` (contract), `TRAINING.md`, `PRACTICE.md`, `driving-dataset-card.md`.
- Local smoke test: `python -m participants.selftest` (toy track only, not competition settings).
- `check_submission.py` is `python -m participants.check_submission --source <dir> --weights <dir> [--smoke]`.
  Run it before every submission.

## Constraints

- `check_submission.py`, the simulator and Godot data generation import the organizers' **full
  scoring checkout** (`simulation.*`), which the template does not ship. Anonymous access to
  `github.com/Zakee47/cognition-grand-prix` failed on 2026-12-05. The template README says it
  intentionally omits the simulator, so plan without it: train on the dataset, test via portal practice.
- Training data: "Download dataset" in the team garage (needs sign-in). Verify SHA-256, use only
  the current release (real 12–15 m track widths), and don't mix in old-width or legacy NumPy-render data.
  Pair frames only within one shard and episode with consecutive ticks.
- The dev laptop has an AMD iGPU only; train on a remote/allocated GPU.

## Local setup

- `inertia/.venv` (Python 3.12, modal, numpy, huggingface_hub); `inertia/.env` holds `HF_TOKEN`.
- Weights repo: `crawall/inertia` on Hugging Face (`driver_config.json`; source copy in `scripts/`).
- Modal volume `gp-data`: zip plus verified `gp-dataset/` (40 shards). $250 credits.
- Local tests: `PYTHONPATH=stubs:inertia`. `stubs/` fakes `simulation.*`; never copy it into the repo.
- Local dataset copy: `dataset/` (zip, `manifest.json`, `shards/`); `localdata/` holds a few sample shards.
- Released shards have no radar/situation records, so pit field names come from the template docs only.
- **GP2 candidate (2026-12-05 21:55)**: code `71f2f13bec6d62d2726b3dac971e7dfa4be9a8ff` (crawallw/inertia branch `gp2`, adds a 2-tick practice frame probe; previous `143d622`:
  BLAS 1-thread, fast pooling, traffic stops behind stopped cars) + weights `5d171902b088481f31d748c706a169a6b42cabee` (gain 0.7 after godot-speed-check; previous gain-0.9 config `09887c5`)
  (crawall/inertia: d1-all, speed_gain 0.9). Local sim margins do not predict Godot track limits; tune gain from practice telemetry.
- Local simulator: `simenv/` (public `cognition-grand-prix-sim`; 160×120 CPU camera, not the Godot view).
- **2026-12-05 18:25: teammate DxMarch restructured `dev/model`** (`inertia/` package, uv, tests; `research/` dropped;
  new `inertia/driver.py` has no traffic layer and rejects unknown config keys such as `"traffic"`). The repo's own
  `AGENTS.md` now governs it: don't commit or push without being asked. My tooling survives as a snapshot of commit
  `44b8b4e` in `cloud_job/src/` (`scripts/`, `notes/` symlink there). Round-2 candidate pair: code `ea261fb…` (branch fix/blas-threads: BLAS 1-thread + fast pooling; fixes practice driver_timeout) +
  weights `3046d61…` (crawall/inertia). Detached cloud job: `cloud_job/offline_job.py`, results on volume
  `gp-data` under `offline_job/<stamp>/` (report.md, candidate/).
- (Superseded) Tooling lived in the repo: `inertia-model/research/` (branch `dev/model`, pushed to `fork`); `scripts/` and `notes/`
  here are symlinks into it. Its README documents setup + workflow for teammates. Working state stays here, outside git:
  `export INERTIA_WORK=/home/casimir/Programming/momenTUM2026` before running scripts (mlflow/, weights_runs/, dagger_data/).
  Commit changes to scripts in the worktree, never leave them only here.
- Closed-loop laps: `INERTIA_WORK=$PWD inertia/.venv/bin/python scripts/run_laps.py --run-key <name> --weights <dir> --source inertia-model`
  (`GP_SIM=$PWD/simenv/bin/gp-sim`).
- **Experiment tracking: MLflow** (store `mlflow/mlflow.db`, experiment `inertia-driver`, one run per `run_key`). Log every
  training run (`scripts/tracking.py import-train weights_runs/<name>`) and every lap evaluation (`run_laps.py` logs itself).
  UI: `inertia/.venv/bin/mlflow ui --backend-store-uri sqlite:///$PWD/mlflow/mlflow.db`.
- Learned driver: `scripts/model_v1/` (Modal GPU training, eval), `scripts/dagger/` (oracle + DAgger); staged weights in
  `weights_stage/`; `driver_config.json` `"policy"` picks `cv` or `learned`. Round-1 submission: code `b2bca1a…`, weights `2362887…`.

## Session roles: orchestrator and workers

This is a standing instruction from the user: it counts as asking in words for separate sessions.

- **Orchestrator** = the session the user titled "Orchestrator" (or any session the user tells "you are the
  orchestrator"). It plans experiments, reviews results, compares runs in MLflow, and decides what to try next.
  It does **not** train, run laps, or edit driver code itself. Each experiment or code change goes to its own worker
  session via `start_session` (`initiation: "user_asked"` when the user asked for it, `context: "fresh"`).
  Quick reads (a file, an MLflow query, a report) stay in the orchestrator.
- **Workers** run one experiment or one code change each and stop. Never start further sessions from a worker.
- **Folders:** workers get `use_worktree: true` (a worktree of this workspace repo). A new worktree has empty
  `inertia/`, `template/` and no data, so **every brief's first step is `tools/wt-setup.sh`** (run in the worktree root):
  it makes `inertia/` a worktree of the main `inertia` repo on a branch named after the worker's branch, and symlinks
  `dataset/`, `mlflow/`, `weights_*`, `simenv/` etc. to the main checkout, so all runs log to the one MLflow store.
  Use `INERTIA_WORK=/home/casimir/Programming/momenTUM2026` for scripts. Code changes go on the worker's `inertia`
  branch (follow `inertia/AGENTS.md`: no commit/push unless told); results/notes go in the worker's workspace branch.
  Pure read-only digging may use `use_worktree: false`. After archiving a worker: `git -C inertia worktree prune`.
- **Model:** sweeps, lap evals and log digging on `sonnet`; model/architecture design on the default model.
- **Every brief contains:** goal and hypothesis, exact commands or files, `run_key`, compute/credit budget
  (Modal $ limit, max wall time), the round deadline it must beat, and what "done" means.
- **Every worker's final message starts with one line** (the orchestrator only sees its first ~400 characters):
  `RESULT <run_key>: <metric summary, e.g. lap time / off-track count / held-out val loss> | verdict: better/worse/inconclusive | report: notes/experiments/<run_key>.md`
  then writes the full report to `notes/experiments/<run_key>.md` (config, commands, numbers, MLflow run id, weights path, problems)
  and logs to MLflow as above.
- **Reviewing:** when a worker reports back, the orchestrator reads `notes/experiments/<run_key>.md` and MLflow, never trusting
  the one-liner alone, and keeps a running table in `notes/experiments/INDEX.md` (run_key, date, hypothesis, result, verdict).
- When a worker's report wakes the orchestrator, it can only *propose* the next experiment (a card); the user clicks to start it.
  Submissions (HF push, portal pin) are always the user's call.

## Decisions GP3 to GP6 (2026-12-06)

Goal for every choice: championship points. Points need to be on track at the flag plus a valid pit stop on two compounds, so reliability came first. Entries: `docs/SUBMISSIONS.md`. Reports: `eval/reports/`.

- **GP2 rerun:** clean but slow (d1, gain 0.7, qualified 6th of 7). Still running at the cutoff with the pit done, rescored as P3 for 15 points. Lesson: stay on track with the stop served, every classified place scores.
- **Model: d2-all at gain 0.95.** Overnight benchmark vs bots: clean in 16/16 normal-bot races, 15/16 hard-bot races, 10/10 held-out circuits. d3 (DAgger on race-camera frames) was cleaner solo but crashed in 6 to 9 of 16 bot races. d3 on faster teacher labels (la14/la16) and d4 were no better. Lap memory gave a small gain on public tracks only. Not used.
- **Adaptive speed gain** (code `9f161db`): +step per clean lap, -0.1 per new track-limit strike, frozen at 2 strikes. Sim: 14 to 34 s faster per 10-lap race than fixed 0.95, fewer black flags under strict limits.
- **Stall fix:** organizer rule, below 0.25 m/s for 20 s retires the car. Our traffic layer stopped behind stopped cars (`traffic_min_speed` 0). Set to 1.0, steering-around bias left off (it caused stalls). Sim: stall DNFs 8/8 to 0/8 with stopped cars ahead, 2/8 to 0/8 in normal races.
- **Pit on lap 2, medium then hard (`pit_early`).** Tyre sweep: all sensible plans within about 3 s of 716 s, traffic noise 30 to 100 s. With bots only the current plan had no bad races. Early request leaves 8 laps to retry, which matters because a missed stop means 0 points.
- **CPU inference, not GPU.** One small frame per 50 ms: about 4 ms on one CPU core, 0 late replies at Spa. GPU adds launch and copy overhead, CUDA startup against the 15 s load limit, and rare stalls, and two late replies in a row retire the car. Training stays on GPUs in PyTorch.
- **Practice timeouts were the organizers' infrastructure** (their minimum per-action latency was 31 ms, one action took 4.6 s). Our race latency: median 4.6 ms, max 36 ms.
- **GP3 (Spa):** replaced the gain-0.95 entry with adaptive gain at 09:17 after its practice run timed out. Qualified 4th, raced to P2, 18 points, 0 contacts, 0 strikes.
- **GP4 (Zandvoort):** GP3 practice showed straights at 7.0 to 7.3 m/s under the 8 m/s maximum, so start gain 1.05, max 1.3, cap 9.5, plus the stall fix. Practice: 2 laps, 50.27 s, 0 strikes, top speed 8.0. Qualified 4th, won, the only valid finisher, 25 points. Championship 58, next best 27.
- **GP5 + GP6 (hidden, one entry, no practice):** protect the lead. Start gain back at 0.95, adaptive up to 1.25, stall fix, pit lap 2. Weights commit `ebb0067a…`, submitted 11:50, replacing an 11:37 entry with the fast GP4 config.
