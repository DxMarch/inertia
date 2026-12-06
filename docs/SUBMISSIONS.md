# Submissions

Every official entry pins this repository (`https://github.com/DxMarch/inertia`) at a commit and the
public Hugging Face model repo `https://huggingface.co/crawall/inertia` at a commit. The weights
repo holds exactly two files: `inertia.weights.npz` (the CNN) and `driver_config.json` (runtime
settings read by `inertia/driver.py`).

## Final entries

| Round | Code commit | Weights commit | Contents |
|---|---|---|---|
| GP2 rerun | `25f2d2a641a45b6b255d0a5db1f74249c43ca77d` | `5d171902b088481f31d748c706a169a6b42cabee` | d1 weights, `speed_gain` 0.7 |
| GP3 (Spa) | `9f161db5114bfaa2c080b7002495b6edb5ee3d36` | `f783f86fa86e2604ae06ac6351ff4ec193cc9315` | d2 weights, adaptive gain 0.95 → max 1.2 |
| GP4 (Zandvoort) | `9f161db5114bfaa2c080b7002495b6edb5ee3d36` | `63a93c2110da540c30d6f758d3f8257d4473707e` | d2 weights, adaptive gain 1.05 → max 1.3, `traffic_min_speed` 1.0 |
| GP5 + GP6 (hidden) | `9f161db5114bfaa2c080b7002495b6edb5ee3d36` | `ebb0067a4b795076db85934a6189140ee29f45fc` | d2 weights, adaptive gain 0.95 → max 1.25, `traffic_min_speed` 1.0 |

All d2 entries use the same weights file (sha256 `6d845d0ecfbf…`). Only `driver_config.json` changes
between them.

## Where the weights come from

- **d1:** imitation learning on the organizers' driving dataset plus DAgger rollouts in the public
  simulator. A privileged oracle (map-aware racing line) labels the frames the camera policy sees.
- **d2:** a further DAgger iteration of d1 (`inertia/training/dagger/`, `inertia/training/train.py`), trained on
  all four public circuits.
- No other teams' data or code, no hand-coded track maps at runtime: the driver sees only the camera
  frame, its speed and the observation fields the organizers provide.

## Runtime behaviour (config keys)

- `speed_gain`, `adaptive_gain`, `gain_*`: the speed head's output is scaled by a gain that rises after
  each clean lap and drops after each track-limit strike (read from `car_state.track_limit_strikes`).
- `traffic*`: radar-based following distance. `traffic_min_speed` 1.0 keeps us moving behind a
  stopped car (the 0.25 m/s / 20 s retirement rule).
- `pit_early`: request the mandatory stop when the pit window opens, on an unused compound.

How we chose each config: `eval/README.md` and `eval/reports/`.
