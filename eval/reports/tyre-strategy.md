# tyre-strategy (2026-12-06)

**Verdict: keep the current plan (medium start, request the stop as soon as the window opens, fresh unused compound = hard). No config change recommended; the plan choice is worth <0.5% of race time.**

Code: `inertia` branch `tyre-strategy`, commit `99d73957dca896fbc6ab535747408ca7bf0632a5` (local only, base casimir/main `25f2d2a`).
Adds driver_config keys `start_tyre` (1 soft/2 medium/3 hard), `pit_lap` (request the stop on that lap), `pit_compound`; all 0 = current behaviour.
Workspace: `cloud_job/racesim_job.py` (per-race `cfg` override + `sweep` entrypoint), `cloud_job/tyre_jobs.py`, `cloud_job/tyre_analyze.py`.
Raw results: `racesim_runs/tyre-strategy/{solo,bots}.json`. Weights: copy of `weights_stage_gp3_d2g095` (gain 0.95). Not logged to MLflow.

## Commands
    export RACESIM_SRC=$PWD/inertia-racesim RACESIM_POLICY=<worktree>/inertia RACESIM_WEIGHTS=$PWD/weights_stage_gp3_d2g095
    python3 cloud_job/tyre_jobs.py solo > solo.json
    inertia/.venv/bin/modal run cloud_job/racesim_job.py::sweep --jobs-file solo.json --out racesim_runs/tyre-strategy/solo.json
    python3 cloud_job/tyre_analyze.py racesim_runs/tyre-strategy/solo.json

## Solo, 10 laps, 4 tracks (mean race time s; "vs current" = mean delta over tracks; 2 seeds at wear 1.0, 1 seed at 1.5)
Wear scale 1.0 (current = 715.9 s):
| plan (start>second@pit lap) | Silverstone | Spa | Spielberg | Zandvoort | vs current |
|---|---|---|---|---|---|
| H>M@6 | 779.6 | 932.1 | 555.4 | 584.0 | -3.1 |
| M>H@4 | 779.8 | 932.4 | 555.6 | 584.3 | -2.9 |
| H>S@8 | 782.4 | 936.0 | 557.1 | 585.7 | -0.6 |
| S>H@2 | 782.3 | 936.2 | 557.4 | 586.1 | -0.4 |
| current (M>H@2) | 782.9 | 935.7 | 558.3 | 586.8 | 0 |
| nostop hard | 785.9 | 942.5 | 556.1 | 585.3 | +1.5 |
| M>H@6 / H>M@4 | ~787 | ~944 | ~557.7 | ~588 | +3.3..3.6 |
| M>S@2 / H>S@2 | 797 | 950 | 577 | 599 | +14..17 |
| S>M@2, M>S@8, H>M@2, M>H@8 | 806-811 | 982-986 | 562-565 | 594-598 | +20..24 |
| S>M/H@6 | 839 | 1025 | 566 | 606 | +43 |
| S>M/H@8 | 915 | 1113 | 601 | 660 | +106 |
| nostop medium / soft | 849 / 986 | 1032 / 1197 | 569 / 650 | 610 / 713 | +49 / +170 |

Wear scale 1.5 (current = 731.3 s): same ordering; M>H@4 -3.0, H>M@6 -2.6, S>H@2 +0.7, H>S@8 +1.3; anything with a soft stint longer than ~2 laps or a late stop on worn medium/hard is far worse (S>M@8 +151, M>H@8 +52).

Reading: any "sane" plan (hard involved, stop early/mid, soft only for a short stint) lands within ~3 s of 716 s (<0.5%). The ±3 s ordering is not smooth in pit lap (M>H@4 -2.9 but M>H@6 +3.6), so it is pit-entry/lap-boundary quantisation, not signal. The only large effects are avoidable mistakes: a soft stint of ≥4 laps (cliff at wear 0.68), a stop at lap 8 on worn tyres, or no stop. The sqrt(grip) speed scaling means soft-fresh vs hard-fresh is only ~±3.5% speed (sqrt(1.08)=1.039, sqrt(0.94)=0.970), which is why compound choice barely matters over 10 laps.

## With 3 bots (solo-vs-bots, 2 seeds x 4 tracks, 45/48 races OK, 3 lost to Modal preemption)
Mean over tracks (seed-mean): current 861.2, H>S@8 861.3, H>M@6 861.5, M>H@4 872.7. Race time is dominated by traffic (single-race spread 30-100 s, e.g. Spielberg M>H@4 seed 1 = 755 s vs 651 s seed 0), so no plan separates from noise. Plans other than current also produced two black-flag/DNF races out of ~30 (H>S@8 Spielberg s0, S>H@2 Silverstone s1) and a 4th-place DNF-like finish (H>M@6 Spielberg s0); the current plan had none. Not significant statistically, but nothing argues for changing.

## Pit-lane cost
Not isolated per track (sim does not import locally; lane length not read). Indirect evidence: "nostop hard" (no stop at all, hard tyres wear 0.62x) is only +1.5 s slower than the current plan, and 4.6 s slower than H>M@6, i.e. a stop's lane time (2.5 s box + lane at 2 m/s) is roughly repaid by fresh grip; on Spielberg/Zandvoort nostop hard is even equal to the best stop plans. Hence the mandatory stop is cheap here and there is no point delaying it for time.

## Recommendation
Keep `pit_early=1`, medium start, `choose_pit_compound` (picks hard). Reasons: no plan beats it outside noise; it is the lowest-risk under wear 1.5; stopping early avoids worn-tyre exposure if the server wears faster; it already reads compound specs from `race_info` for the start choice (choose_starting_tyre uses `race_info["compounds"]`; `choose_pit_compound` and `recommend_pit_action` still use DEFAULT_COMPOUND_SPECS, which could be switched to `race_info` specs if the server's differ — untested). If the server's compounds differ a lot from defaults, H>M@6 / M>H@4 are the ones to try, but not worth changing blind.
Do not use: start soft with stop after lap 4, any late (lap 8) stop on soft/medium, or no stop.
Caveats: grip scaling in this sim is only a proxy for Godot; traffic-induced track-limit/contact strikes matter more than tyres in races.
