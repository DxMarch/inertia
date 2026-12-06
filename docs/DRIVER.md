# The driver contract

How the official runner calls our driver. Source: the template's
[SUBMISSION.md](https://github.com/Zakee47/cognition-grand-prix-contestant-template/blob/2e364bbd32500f60cd3b542bd6ce4cfd17fde282/SUBMISSION.md).

## Lifecycle

1. The runner imports `Drive` from `driver.py` at the repo root. It selects
   a driving policy but keeps the same tyre and mandatory-pit strategy for all.
2. It constructs `Drive()` with no arguments and calls `load(weights_dir)` once,
   with the staged Hugging Face tree (or `None`).
3. Before a race it may call `choose_starting_tyre(race_info) -> "soft" | "medium" | "hard"`.
4. Every control tick it calls `drive(observation)`, which must return a
   `simulation.grand_prix.policy.Action`. A look-alike class is rejected, so
   race-time code imports `Action` from `simulation`, which the official servers provide.

## Select a policy

Put a UTF-8 `policy.txt` in the root of the staged weights tree, containing
one of these names. No environment variable or entry-point override is needed.

| Policy | Required checkpoint in the weights root |
| --- | --- |
| `cv-planner-tuned` | None |
| `cv-planner-untuned` | None |
| `learned-perception` | `learned-perception.pt` |
| `learned-residual-ppo` | `learned-perception.pt`, `actor.pt` |
| `lap-memory` | `learned-perception.pt` |
| `e2e-imitation` | `e2e-imitation.pt` |

Without `policy.txt`, `Drive` uses learned perception if its checkpoint is
staged, otherwise the tuned classical planner. Learned perception led the
documented solo leaderboard; the tuned classical planner is the weightless
default. Lap memory, imitation, and residual PPO are opt-in. To stage the
residual PPO update-6 challenger, see [the staging instructions](TRAINING.md#stage-the-update-6-challenger).
An unknown name or an explicitly
selected model with a missing checkpoint fails at load.

## Limits

| Limit | Value |
| --- | --- |
| Startup (import, construct, `load`) | 10 s preflight; 15 s practice, qualifying and race |
| Action deadline, wall clock incl. transport | 50 ms race; 100 ms practice and qualifying |
| Race hardware | All cars share one H100 |
| Environment | Python 3.12, PyTorch 2.6.0, NumPy; offline, no env vars, no secrets |
| Repo trees | 100 MiB total, 25 MiB per file, 2,000 files (GitHub and Hugging Face each) |

What a missed deadline costs is unclear: we have assumed the car only misses that
step, but the template says a worker timeout closes its process. The local
simulator enforces no time limits. `load` may only read files inside
`weights_dir`; any failure there fails the run.

## Camera CNN weights for local tooling

The evaluation and DAgger tools can load the inherited camera CNN via
`inertia.policy.cnn_driver:Driver`. These weights do not select a policy through
`driver:Drive`, and this local entry point is distinct from the factory's pinned
external [Casimir GP3 policy](TRAINING.md#compare-casimirs-gp3-submission).

- `inertia.weights.npz`: the CNN checkpoint, format `inertia-cnn-v1`. Float32
  tensors (`conv{i}.weight`/`.bias` with batch norm folded in, then
  `fc{i}.weight`/`.bias`) in PyTorch layout, plus a JSON `meta` string with the
  crop, normalisation, strides, `flat_chw` and output indices. Inference is
  NumPy only.
- `driver_config.json` (optional): overrides `speed_cap`, `lost_speed`,
  `steer_ema`, `steer_rate`, `speed_gain`, `pit_early` and `practice_probe`
  (defaults in `inertia/policy/cnn_driver.py`), and the radar traffic layer's `traffic*` and
  `overtake*` keys (defaults in `inertia/strategy/traffic.py`; behind a stopped car
  it stops at the standstill gap, `traffic_min_speed` 0).
  - `pit_early` (default `true`): request the mandatory stop as soon as the pit
    window opens, on the best compound we haven't used, and keep requesting it
    until it is served. `false` leaves the lap to the tyre strategy's
    `recommend_pit_action` (worn tyres or the last window lap).
  - `practice_probe` (default `true`): in practice only, the first two actions
    report the camera frame instead of driving, readable in portal telemetry.
    Call 1: target speed `2 + height/1000 + width/1e6`, steering `mean pixel / 1e4`.
    Call 2: target speed `2 + red fraction` (R > G+40 and R > B+40), steering
    `green fraction / 100` (G > R+20 and G > B+20).
  `"policy": "learned"` from older configs is accepted; any other policy and
  unknown keys fail `load`.

## Observation

| Field | Contents |
| --- | --- |
| `frame` | `uint8` RGB, `(240, 320, 3)`, Godot onboard camera. Preflight may use other sizes. |
| `previous_frame` | Our previous tick's frame, or `None` on the first tick or after a gap |
| `speed_mps` | Current speed (about 0–7 m/s in the dataset) |
| `tick`, `phase` | Zero-based tick; `race`, `practice`, `preflight` or `official` |
| `opponents` | 4 nearest cars, each with `valid`, `range_m`, `longitudinal_m`, `lateral_m`, `side`, `track_gap_m`, `closing_speed_mps`, `track_closing_speed_mps`, `relative_heading_rad`, `length_m`, `width_m`. All invalid when solo. |
| `car_state` | Optional: `damage_fraction`, `tyre_wear` (0–1), `tyre_compound`, `track_limit_strikes` |
| `tyre_wear` | 0 (fresh) to 1 (worn), when tyres are simulated |
| `situation` | Optional race state, below |

`situation` fields:
- Timing and grip: `position`, `lap`, `total_laps`, `gap_ahead_m`, `gap_behind_m`, `grip_fraction`
- Tyres: `tyre_compound`, `tyre_age_laps`, `compounds_used`, `track_degradation`, `track_abrasion`, `two_compound_satisfied`
- Pits: `pit_window_open`, `pit_status`, `pit_requested`, `pit_compound_requested`, `mandatory_stop_served`

`race_info` for `choose_starting_tyre`: `track_length_m`, `total_laps`,
`track_degradation`, `track_abrasion`, `available_compounds`, `compounds`,
`pit_window_start_lap`, `pit_window_end_lap`, `mandatory_pit`, `mandatory_two_compounds`.

## Action

`Action(steering_rad, target_speed_mps, pit_request=False, pit_compound=None)`

- `steering_rad` must be finite. The dataset's teachers stay within ±0.4 rad.
- `target_speed_mps` must be finite and non-negative. The car accelerates or
  brakes towards it; there is no throttle or brake control.
- `pit_request=True` queues a stop at the next pit entry, fitting `pit_compound`.
  See the pit stop notes in [CHALLENGE.md](CHALLENGE.md#pit-stops).

## Racing effects

- Slipstream adds speed on straights when following within a 1 s gap, from zero
  at 0.30 s or less up to full strength at 0.60 s. No tow under yellow flags or
  when we lower our target speed to brake.
- Dirty air reduces cornering grip, even at gaps too short for a tow.
- Neither is an observation field: estimate them from `opponents`.
  `situation.grip_fraction` includes dirty-air grip loss.
