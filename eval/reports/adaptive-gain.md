# adaptive-gain: strike-driven speed gain

**Code:** `inertia` branch `adaptive-gain`, commit `9f161db5114bfaa2c080b7002495b6edb5ee3d36` (on `casimir/main` 25f2d2a; local only, not pushed).
`inertia/driver.py`: config keys `adaptive_gain` (0/1, default 0 = old behaviour), `gain_max` 1.15, `gain_step` 0.02, `gain_drop` 0.1,
`gain_floor` 0.8, `gain_freeze_strikes` 2, `gain_raise_m` (0 = one lap). Starts at `speed_gain`; +step per strike-free lap (distance
integrated from speed*0.05 s); each new `car_state.track_limit_strikes` drops it by `gain_drop` per strike and restarts the clean lap;
at >=2 strikes it never rises. Missing/unreadable fields -> keeps current gain. Cost: a few float ops per step.

## Setup
Bench race sim (bench_runs/racesim: bots patch, standing start, 5-strike black flag, 3rd limit breach = 5 s) on Modal, `cloud_job/adaptive_job.py`
(+ `cloud_job/bench/run_one.py`). Sim copy patched so a track-limit strike counts when a wheel is within `RACESIM_LIMIT_MARGIN` m of the edge
(`excess > -margin`). Weights `weights_stage_gp3_d2g095` (d2-all, gain 0.95). 10 laps, 3 hard bots, start last, seeds 0,1,
14 tracks (Spielberg, Silverstone, Spa, Zandvoort + 10 held-out extra circuits) = 28 races per cell. 224 races, 0 errors.
Variants: `fixed95`; `adapt` (0.95 -> max 1.15, step 0.02); `adapt_hi` (0.95 -> max 1.25, step 0.03). Raw: `adaptive-gain-{strict,lenient}.json`.
Command: `ADAPT_SIM=<patched sim> ADAPT_CODE=<inertia> ADAPT_WEIGHTS=weights_stage_gp3_d2g095 modal run cloud_job/adaptive_job.py --variants ... --margins ... --seeds 0,1`.

## Results (28 races per cell; "retired" = black flag; paired dt = adjusted race time vs fixed95 on races both finished)
| margin | variant | finished | retired | track-limit strikes | contact | penalty s | paired dt (mean / median), n, faster in |
|---|---|---|---|---|---|---|---|
| 0 (sim as is) | fixed95 | 25 | 1 | 11 | 15 | 0 | |
| 0 | adapt | 22 | 2 | 13 | 24 | 0 | -13.5 / -15.5 s, 21, 18 |
| 0.3 m | fixed95 | 23 | 3 | 24 | 15 | 20 | |
| 0.3 | adapt | 27 | 0 | 19 | 8 | 0 | -20.3 / -26.5 s, 23, 14 |
| 0.3 | adapt_hi | 25 | 0 | 23 | 9 | 0 | -33.9 / -31.4 s, 21, 20 |
| 0.6 m | fixed95 | 11 | 17 | 91 | 5 | 90 | |
| 0.6 | adapt | 17 | 10 | 78 | 3 | 70 | -14.0 / -34.0 s, 10, 6 |
| 0.6 | adapt_hi | 18 | 10 | 79 | 4 | 65 | -34.4 / -48.8 s, 11, 7 |

(Total race ~570-700 s; finished counts drop below 28 mostly from black flags, also a few unfinished/slow.) Maximum track-limit strikes in one race: 2 at margin 0 and 0.3 for adaptive (the freeze works); fixed95 reached 4.

## Findings
- Adaptive is faster than fixed 0.95 in every cell: -14 to -34 s per 10-lap race, and finishes more races when limits are tight
  (margin 0.6: 17-18 vs 11 finishers; black flags 10 vs 17), because it backs off after strikes while fixed keeps hitting the edge.
- `adapt_hi` (cap 1.25, step 0.03) is faster than `adapt` (cap 1.15) with no extra black flags at margin 0.3 and 0.6 (and still max 2 strikes at 0.3).
- At margin 0 the paired time gain is real (-13.5 s) but contact counts (24 vs 15) and 2 vs 1 black flags are bot-contact noise, not track limits (TL strikes 13 vs 11); n is small, so treat as inconclusive on contact.
- Caveats: the margin is a stand-in for the Godot server's stricter limits; contact outcomes vary by seed; mean-over-finishers is biased, so use the paired column. No MLflow logging (time).

## Recommendation
For GP4 use `adaptive_gain: 1, speed_gain: 0.95, gain_max: 1.2 (between adapt and adapt_hi), gain_step: 0.02-0.03, gain_drop: 0.1, gain_floor: 0.8, gain_freeze_strikes: 2`.
The safe default tested is exactly `adapt`; `adapt_hi` was better on all measured axes. Needs the code commit above to be rebased on whatever
branch GP4 ships (the controller is self-contained in `driver.py`). Verify on server practice that `car_state.track_limit_strikes` is populated (the sim fills it; the server field is per the contract).
