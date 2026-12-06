# research/: training, evaluation and tooling for the inertia driver

Everything needed to reproduce and extend our driver. The **submitted driver** is only `driver.py` +
`participants/baseline.py` + `participants/learned_policy.py` (+ `cv_planner.py`) and needs just NumPy;
nothing in `research/` is imported by it. No weights, datasets or secrets are stored in this repo.

## What the driver is

`driver:Drive` → `participants/baseline.Driver`. `driver_config.json` in the **Hugging Face weights repo**
(`crawall/inertia`) selects the behaviour (see `driver_config.example.json`):

| key | meaning |
|---|---|
| `policy` | `"cv"` (hand-written road-geometry planner, default) or `"learned"` (CNN in `inertia.weights.npz`) |
| `speed_cap` / `lost_speed` | final clamp on target speed / speed used when the road is not visible |
| `steer_ema`, `steer_rate` | learned policy only: steering low-pass weight and max change per step (rad) |
| `speed_gain` | learned policy only: multiplier on the predicted target speed (before grip scaling + clamp) |

A source commit and a weights commit **must be paired**: running a `dev/model` source with an HF config
without `"policy": "learned"` silently runs `cv`, and old source ignores the new keys.

Learned model (`learned_policy.py`, trained by `research/scripts/model_v1/train*.py`): 4 conv layers
(24-32-48-64, BN folded at export) → flatten → dropout → 128 dense → heads: one shared steering output, one speed
output per labelling expert (inference uses one of them), and an auxiliary curvature output. Input: sky cropped,
2×2 pooled to 72×160. No speed input (target speed ≈ measured speed in the data, so the net would copy it).
Inference is plain NumPy (~4-5 ms/step single thread).

Not handled yet: opponents (radar slots are ignored; only pit logic uses `situation`), traffic/slipstream,
pit stops untested in any simulator (rule: pit at first opportunity, start medium, request an unused compound;
`participants/tyre_strategy.py` from the template is not used yet).

## Environments

1. **Tools env** (any Python ≥3.10; used for MLflow, Modal client, HF upload): `pip install -r research/requirements.txt`.
2. **Sim env** (separate venv recommended): `pip install git+https://github.com/Zakee47/cognition-grand-prix-sim.git`.
   Provides the `simulation` package (needed to import the driver: `from simulation.grand_prix.policy import ...`) and
   the `gp-sim` CLI. Solo laps only (no opponents, tyres or pits); its camera is 160×120 CPU-rendered with kerbs and
   different textures, **not** the 320×240 Godot camera used in races.
3. **Modal** for GPU training: `modal setup`; GPU functions need a payment method on the account.
4. **Hugging Face**: `HF_TOKEN` env var for uploading weights (never commit it).

`research/results/mlflow.db` is a committed snapshot of the MLflow store (experiment `inertia-driver`: params,
metrics, per-run tags) so teammates can browse results without re-running. Artifacts (weights `.npz`, configs) are
not included, so artifact links in the UI will be dead. The live store is `research/mlflow/` and stays git-ignored;
refresh the snapshot with `cp research/mlflow/mlflow.db research/results/mlflow.db` and commit.

Working state lives outside git in `$INERTIA_WORK` (default `research/`): `mlflow/`, `weights_runs/`,
`dagger_data/`, `dataset/`. All of these are git-ignored.

## Workflow (run from the repo root)

```sh
# 0. Data: download the pinned dataset zip from the team garage (see driving-dataset-card.md), then
modal volume create gp-data && modal volume put gp-data grand-prix-driving-dataset-expanded.zip
modal run research/scripts/unzip_verify.py              # unzip on the volume + SHA-256 check of all 40 shards
modal run research/scripts/model_v1/preprocess.py       # pool to 120x160 + label table -> /data/v1  (skips legacy-render shards)

# 1. Train (A10G, ~1 min for 25 epochs). Zandvoort is held out unless --all-tracks.
modal run research/scripts/model_v1/train.py --name v1-heldout --epochs 25
modal run research/scripts/model_v1/train.py --name v1-all --epochs 25 --all-tracks   # the model we ship
modal volume get gp-data v1/runs/v1-all research/weights_runs/                        # weights + report + reference

# 2. Log + check
python research/scripts/tracking.py import-train research/weights_runs/v1-all         # -> MLflow
PYTHONPATH=. python research/scripts/model_v1/check_port.py research/weights_runs/v1-all   # NumPy == PyTorch
PYTHONPATH=. python research/scripts/model_v1/eval_local.py research/weights_runs/v1-all    # open-loop, held-out Zandvoort

# 3. Closed-loop laps in the public sim (tracks x seeds, offline + single-threaded, logged to MLflow)
cp research/driver_config.example.json research/weights_runs/v1-all/driver_config.json
python research/scripts/run_laps.py --run-key v1-all --weights research/weights_runs/v1-all --seeds 0 1 2
python research/scripts/sweep_speed.py --base research/weights_runs/v1-all --prefix v1-all --gains 1.0 1.15 1.25
mlflow ui --backend-store-uri sqlite:///$PWD/research/mlflow/mlflow.db

# Browse the committed snapshot of our experiment history (read-only copy; no artifacts/weights):
mlflow ui --backend-store-uri sqlite:///$PWD/research/results/mlflow.db

# 4. Stage + publish weights, then submit (garage -> Event rounds -> Submit): code SHA + weights SHA
#    upload inertia.weights.npz + driver_config.json to the HF repo, verify a fresh clone + fresh download offline.
```

`run_laps.py` runs `git archive HEAD` of the source, so **only committed code is tested** (like the worker).
Set `GP_SIM=/path/to/gp-sim` if the sim lives in another venv; `GP_DATASET` points at the unzipped dataset.

## DAgger (privileged-expert distillation; in progress)

The dataset's expert drives at ≤ 5.4 m/s, far below the car's limits (mu ≈ 1.05, v_max 8 in the controller). In the
sim a map-based pure-pursuit **oracle** (`dagger/expert.py`) laps cleanly with lateral-accel limits up to 12 m/s²
(Spielberg 46 s vs ~60 s for our best learned lap), so labels are no longer the bottleneck.

```sh
# oracle lap times for a grid of expert limits (sim venv python)
python research/scripts/dagger/oracle_laps.py out.json --lat 4.2 8 12 --brake 5.6 10
# collect: learner drives (clean / steering-noise / expert takeovers), oracle labels the visited states
python research/scripts/dagger/collect.py research/dagger_data/iter0 --weights research/weights_runs/v1-all --lat 7 --brake 8
# upload to the Modal volume (/data/dagger/iter0) and train with the mixed Godot + sim data
modal volume put gp-data research/dagger_data/iter0 dagger/iter0
modal run research/scripts/model_v1/train_dagger.py --name d0 --dagger iter0 --epochs 25
```

Iteration 0 result (learner = round-1 model, expert lat 7 / brake 8, 108 rollouts on Spielberg/Silverstone/Spa,
~36k frames; Zandvoort held out of the DAgger data): the student laps cleanly at `speed_gain` 1.0 with `steer_ema` 0.8.
Sum of one lap per track (seeds 0-2): cv 401 s → round-1 model 305 s (gain 1.15) → **d0-all 251 s** (oracle 246 s at the
same limits). Held-out Zandvoort alone: 62.6 s → 54.1 s. Godot held-out steering did not regress (MAE 0.028, corr 0.95).

Caveat: DAgger frames come from the sim camera, which differs from the Godot camera. `train_dagger.py` mixes both and
reports Godot held-out metrics to catch regressions; the dedicated speed head sees expert speeds only on sim frames.

## Findings worth knowing

- 4 `race_overtake` shards are legacy NumPy renders at 120×160: excluded. `Silverstone_vision_lap` has ~1.85k rows of
  a stalled car (speed 0, target 0): dropped, otherwise it teaches "stop".
- `speed_gain` sweep in the local sim (clean laps = no collision/excursion): 1.25 clean on all 4 tracks, 1.3+ crashes
  on Spa near 545 m. Round 1 was submitted at 1.15 for margin.
- Learned model vs `cv` driver, one lap of each track: ~401 s (cv) → ~352 s (learned, gain 1.0) → ~284 s (gain 1.25).
- Round 1 submission: code `b2bca1ab151f53efda8c5376058884bbe63846dd` (`dev/model` on `crawallw/inertia`),
  weights `23628870a05f8a31523b943f95de8df69623f9c3` (`crawall/inertia`).
- Design notes and the architecture review: `research/notes/model_v1_proposal.md`.
