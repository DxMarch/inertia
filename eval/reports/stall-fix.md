# stall-fix (2026-12-06)

Goal: never sit < 0.25 m/s for 20 s behind a stopped car (config only, inertia@9f161db + gp4_adapt weights).

## Setup
- Daniel's race sim (inertia-racesim c6e4ee0) copied to scratch and patched (sim only, not in repo):
  `RS_RETIRE="idx@t,..."` force-retires bots in place (with `--keep-retired`); ego tracked for speed < 0.25 m/s and retired as "stall" after 20 s; results get `max_stall_s`.
- `cloud_job/racesim_job.py` gained `--cfgs <json list of driver_config overrides>` and `--retire`.
- Commands (RACESIM_SRC=patched sim, RACESIM_POLICY=inertia@9f161db, RACESIM_WEIGHTS=copy of weights_stage_gp4_adapt):
  - stall: `modal run cloud_job/racesim_job.py --laps 10 --opponents 3 --seeds 0,1 --extra "--keep-retired" --retire "0@10,1@25,2@40" --cfgs cfgs.json`
  - normal: same with `--laps 4`, no `--retire`, cfgs = [{}, {min_speed 1.0, bias 0}].
- Scenario is harsh: the 3 bots ahead stop at 10/25/40 s, right in front of us.

## Stall scenario (10 laps, 4 tracks x 2 seeds = 8 races per config)
| traffic_min_speed | overtake_bias | stall DNF | black flag | finished | contacts (sum) | track-limit strikes (sum) |
|---|---|---|---|---|---|---|
| 0.0 (current) | 0 | 8 | 0 | 0 | 0 | 0 |
| 0.5 | 0 | 0 | 3 | 5 | 18 | 0 |
| 0.5 | 0.08 | 1 | 2 | 5 | 9 | 4 |
| 0.5 | 0.15 | 1 | 3 | 4 | 10 | 5 |
| **1.0** | **0** | **0** | 2 | **6** | 15 | 1 |
| 1.0 | 0.08 | 1 | 2 | 5 | 6 | 7 |
| 1.0 | 0.15 | 1 | 1 | 6 | 7 | 7 |
(contacts = contact_strikes of the ego, incl. those on black-flagged runs; contacts with stopped cars are no-fault under the new rule but count as strikes in the sim.)
Any overtake_bias > 0 produced a stall (Spa seed 1: pushed off line, got stuck) and more track-limit strikes. Bias 0 + a creep speed never stalls.

## Normal races (4 laps, seeds 0,1, bots retire only by damage/black flag)
- current: 2 stall DNFs (Spa s0, Zand s1), 1 black flag (Silv s1).
- chosen (1.0 / 0): 0 stalls, same single black flag (Silv s1, identical in both), same race times on the other tracks (Spielberg 300.2, Silverstone 352.6, Zandvoort s0 266.7 vs 277.5). Spa s0 finished (528 s, 2 contacts) where current stalled.

## Chosen config
`traffic_min_speed: 1.0`, `overtake_bias: 0.0` (rest of gp4_adapt unchanged). Staged: `$INERTIA_WORK/weights_stage_gp4_fix/` (npz copied from `weights_stage_gp4_adapt`, full driver_config.json).
Caveat: creeping at >=1 m/s behind a stopped car means we push into it slowly (contacts, no-fault by rule) until the car clears or we slip past; 3 stopped cars in the first 40 s is far worse than a real race. Not tested: 1.5/2.0. Modal spend ~ a few $. Not uploaded/submitted.
