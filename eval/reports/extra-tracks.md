# extra-tracks (2026-12-06)

Goal: ~20 extra circuits usable in Daniel's race sim (origin/devin/1796533325-race-simulator @ 220c1dc), fixed train/held-out split.

## Scale check (decides the source)
TUMFTM racetrack-database length x0.08 reproduces the sim's tracks: Spielberg 345.2 (sim 343), Silverstone 470.9 (471), Spa 560.0 (560), Zandvoort 345.3 (345); widths x0.155 give 1.5-2.1 m total.
F1TENTH repo is NOT consistent (Zandvoort 388 m, Silverstone 458 m, constant 2.2 m width, different start points), so I used the TUM data (LGPL, real-scale) instead.
Daniel's latest sim already has `inertia.racesim.circuits add` (x0.08, widths x0.155, 0.30 m verge, 5 cm map, default runoff 2 m asphalt/10 m grass/armco, no venue entry -> pit lane 40 m right of the start line); I used it unchanged.

## Output (`$INERTIA_WORK/extra_tracks/`)
`<Name>/` x20, `split.json`, `validation.json`, `racesim_extra_tracks.patch` (circuits.py reads env `RACESIM_EXTRA_TRACKS`; note this REPLACES the repo's data/circuits dir), `READY`.
Modal jobs: `cloud_job/extra_tracks_job.py` (geometry + oracle lap, `run_one.py` from claude/keen-zhukovsky-2c3fa7), `cloud_job/extra_tracks_pit.py`.

## Validation (Modal, one oracle solo race, 2 laps, lateral_accel 6 / braking 5, no pit; all 25 checks ~ $0.3)
| track | set | length m | min width m | min radius m | oracle lap s (6/5 params) | mean speed m/s |
|---|---|---|---|---|---|---|
| Suzuka | DROPPED | 464.23 | 1.207 | 1.4 | crash | 6.697 |
| Austin | heldout | 440.6 | 1.715 | 0.96 | 67.182 | 6.401 |
| IMS | heldout | 321.78 | 2.372 | 14.27 | 42.29 | 7.594 |
| Melbourne | heldout | 423.9 | 1.248 | 1.13 | 63.151 | 6.628 |
| MexicoCity | heldout | 343.78 | 1.507 | 0.99 | 54.674 | 6.199 |
| Montreal | heldout | 348.6 | 1.264 | 1.21 | 52.522 | 6.544 |
| Nuerburgring | heldout | 411.53 | 1.18 | 1.21 | 61.933 | 6.488 |
| Oschersleben | heldout | 295.38 | 1.302 | 2.12 | 45.707 | 6.378 |
| SaoPaulo | heldout | 344.37 | 1.384 | 1.4 | 51.578 | 6.568 |
| Shanghai | heldout | 435.62 | 1.555 | 0.63 | 67.96 | 6.281 |
| Sochi | heldout | 467.29 | 1.725 | 1.07 | 70.096 | 6.628 |
| Zandvoort | public-heldout | 345.32 | 1.237 | 1.2 | 52.448 | 6.457 |
| Silverstone | public-train | 470.94 | 1.747 | 1.22 | 67.895 | 6.78 |
| Spa | public-train | 560.0 | 1.22 | 1.16 | 80.626 | 6.841 |
| Spielberg | public-train | 343.32 | 1.938 | 0.89 | 49.182 | 6.906 |
| BrandsHatch | train | 312.36 | 1.155 | 1.83 | 45.431 | 6.858 |
| Budapest | train | 350.15 | 1.182 | 1.42 | 54.241 | 6.355 |
| Catalunya | train | 371.99 | 1.327 | 1.15 | 57.017 | 6.412 |
| Hockenheim | train | 365.54 | 1.145 | 1.0 | 54.443 | 6.617 |
| Monza | train | 463.22 | 1.165 | 1.02 | 65.309 | 7.023 |
| MoscowRaceway | train | 325.06 | 1.506 | 0.95 | 53.724 | 5.964 |
| Norisring | train | 183.66 | 1.596 | 0.82 | 28.11 | 6.415 |
| Sakhir | train | 432.46 | 1.67 | 0.94 | 64.799 | 6.6 |
| Sepang | train | 442.99 | 2.107 | 1.31 | 66.527 | 6.509 |
| YasMarina | train | 443.73 | 1.55 | 0.96 | 70.678 | 6.174 |

Dropped: **Suzuka** (figure-8 crossover, centreline self-intersects; oracle hit the walls 5x, never finished). Others: all finished with 0 strikes.
"edges_simple=false" appears on the 4 public tracks too (inner-edge kinks in tight corners), so it is not a reason to drop.

## Split
Train (10): BrandsHatch, Budapest, Catalunya, Hockenheim, Monza, MoscowRaceway, Norisring, Sakhir, Sepang, YasMarina.
Held-out (10): Austin, IMS, Melbourne, MexicoCity, Montreal, Nuerburgring, Oschersleben, SaoPaulo, Shanghai, Sochi.
public_heldout: Zandvoort; public_train: Spielberg, Silverstone, Spa. Balanced on length (369 vs 383 m mean) and oracle mean speed (6.49 vs 6.57); blocks of 4 sorted by speed.

## Full race with pit (cv driver gp2_g07, 3 laps, 0 opponents, default pit window)
Full race pipeline runs on new tracks (Monza finished clean, Montreal finished with 2 wall hits, Norisring black-flagged for track limits, i.e. the old driver is weak on unseen tracks). `stops: 0` in all three: this run did not trigger a pit stop (3 laps; driver/pit-window config, not a track problem), so a stop on extra tracks is unverified, though the sim supports it via the default pit-lane fallback.

## Problems / caveats
- Oracle lap times use untuned 6/5 params; compare policies only against each other.
- Oracle lap ~28-71 s (Norisring 184 m is short). Practice 130 s cutoff is not a concern.
- Latest sim has no --opponents (race-bots branch only).
- Modal app ap-bLdPMeDCBEOsHSHGlv0wP5 was flagged as crash-looping by the orchestrator; it was already stopped with all results returned.
