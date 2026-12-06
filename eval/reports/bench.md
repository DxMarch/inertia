# bench: race-like benchmark that ranks every candidate driver

Date: 2026-12-06 (SF night). Worker session `bench`, branch `claude/xenodochial-mcnulty-0288af`.
Leaderboard: `notes/experiments/LEADERBOARD.md`. Candidates: `notes/experiments/bench_candidates.json`.

## Results (round B, 05:35 SF; full table in `LEADERBOARD.md`)

**Ranking basis:** clean rate over races + 8 pace + 10 hidden-track runs, then race time. The races are 16 per contender: 4 tracks × 4 seeds against **normal** bots. The 16 races against hard bots are shown alongside.

| candidate | normal-bot races clean | hard-bot races clean | pace gap / clean | **hidden gap / clean** | race time s (normal, Σ per-track means) | submittable |
|---|---|---|---|---|---|---|
| **d2-g095** | **16/16** | 15/16 | +18.6% / 8/8 | **+23.9% / 10/10** (0 strikes) | 3406 | code pushed; weights need HF upload (d2-all npz + gain 0.95) |
| d1-g085 | 16/16 | 16/16 | +34.0% / 8/8 | +39.7% / 10/10 | 3536 | code pushed; npz already on HF (crawall/inertia 5d17190); config needs speed_gain 0.85 |
| gp2-submitted | 16/16 | 7/8 (2 seeds) | +60% / 8/8 | +67% / 10/10 | 3794 | **already on HF** |
| d2-g085 | 15/16 | 14/16 | +31.0% | +36.9% / 10/10 | 3483 | needs HF upload |
| d2-g100-mem-l12-safe | 14/16 | 12/16 | +10.0% | +17.7% / 10/10 | 3373 | code UNPUSHED (local `300e14d`) |
| d2-g100 | 13/16 | 15/16 | +13.5% | +18.4% / 10/10 | 3384 | needs HF upload |
| d3-g095 | 13/16 | 14/16 | +10.8% | +11.3% / 9/10 | 3306 | needs HF upload |
| d3-heldout-g090 | 10/16 | **16/16** | +16.5% | +17.3% / 10/10 | 3371 | needs HF upload |
| d3-heldout-g095 | 7/16 | 12/16 | +10.5% | +11.4% / 10/10 | 3177 | needs HF upload |

Every candidate at gain ≥ 1.15, and d3-g100 and d3-heldout-g100, was clean in at most 6 of 8 hard-bot races. Daniel's precomputed-line driver was clean on only 1 of 10 hidden tracks.

**What decides "clean" in races** (who-hit-whom, below):
- **Start grid:** in about 2 of 3 races, against hard and normal bots alike, we take one strike from a side-swipe by the bot alongside. It is not our fault, but it costs only 1 strike.
- **Fatal contacts mid-race:** these are mostly our faster car (6.3–7.3 m/s) side-by-side with a 4.7–5 m/s bot, about 0–0.5 m ahead. That means our overtakes cut back in or rear-end the bot.
- Single impacts in this sim can add 0.3–0.55 damage.
- So faster candidates must pass more often and fail more often. That is a real risk on race day, but the sim's contact/damage model is a guess.
- The 2-seed hard-only round A was far too noisy to rank on: d2-g100 lost its "clean" status to one start-grid knock.

## Recommendation (06:00 SF, unchanged at the 06:55 final pass)

Final pass at 06:55 SF: no sibling worker had appended new candidates, and the local mem worktree was unchanged (300e14d), so 0 races ran and round B stands.

Following the orchestrator's guidance (gain ≤ 1.0, weigh hidden-track cleanliness heavily):

| | source repo | code SHA (40) | weights repo | weights SHA |
|---|---|---|---|---|
| **Pick: d2-g095** | https://github.com/DxMarch/inertia | `25f2d2a641a45b6b255d0a5db1f74249c43ca77d` | https://huggingface.co/crawall/inertia | **needs HF upload:** `weights_runs/d2-all/inertia.weights.npz` (sha256 `6d845d0e…`) + `driver_config.json` from `weights_runs/d2-all` with `"speed_gain": 0.95` |
| Runner-up: d1-g085 | https://github.com/DxMarch/inertia | `25f2d2a641a45b6b255d0a5db1f74249c43ca77d` | https://huggingface.co/crawall/inertia | **needs HF upload of config only:** the npz is already at `5d171902b088481f31d748c706a169a6b42cabee` (sha256 `70010e7d…`); set `"speed_gain": 0.85` in `driver_config.json` |
| Fallback, no upload: gp2-submitted | https://github.com/DxMarch/inertia | `25f2d2a641a45b6b255d0a5db1f74249c43ca77d` | https://huggingface.co/crawall/inertia | `5d171902b088481f31d748c706a169a6b42cabee` (gain 0.7, about 60% off the oracle) |

**Why d2-g095:**
- It is the only candidate under +25% to the oracle that is clean in all 16 normal-bot races, all 8 pace runs and all 10 hidden tracks (0 strikes, 0 off-track).
- It lost 1 of 16 hard-bot races: at Spa s1 it was still running at 0.93 laps when the race closed (not analysed).
- It is about 15% faster than d1-g085 on the 4 public tracks and on the hidden tracks.

**Alternatives:**
- d3-heldout at 0.90–0.95 laps the hidden tracks faster (+11 to +17%), and dagger-racelook found it the cleanest solo.
- In traffic here, though, it crashed in 6–9 of 16 normal-bot races. Pick it only if you trust our traffic/contact model less than the solo results.

**Caveats:**
- NumPy camera with the dataset look, not Godot.
- The bots and the contact/damage model are guesses.
- Latency is not measured on an H100.
- GP1 was black-flagged at gain 1.3 on the real server, which the sim did not predict. Treat sim cleanliness at gain ≥ 1.0 with care.

## What the bench runs

`cloud_job/bench.py`, Modal only, with one container per race (2 CPU, 4 GiB).

```bash
INERTIA_WORK=$INERTIA_WORK inertia/.venv/bin/modal run cloud_job/bench.py \
    [--only a,b] [--note "..."] [--dry-run] [--smoke --only x --tracks Spielberg --seeds 0 --suites race]
```

A **candidate** is a name, plus code, weights and `driver_config.json` overrides:
- code is either a ref of DxMarch/inertia (`git archive` from the main `inertia` clone) or `code_dir`, a local worktree uploaded as it is;
- weights are a weights dir, staged as it would be submitted: `*.npz` and `*.json` only, without `report.json` or `reference.npz`;
- overrides are merged into `driver_config.json`.

Each round, the bench first merges entries with new names from every
`.claude/worktrees/*/notes/experiments/bench_candidates.json`.

**Cache:** results are stored per (candidate hash, suite, track, seed) in `$INERTIA_WORK/bench_runs/results/<hash>/`.
- The hash covers the staged code tree, the staged weights (after overrides), the sim identity, the tracks, seeds and bot
  difficulty, and `cloud_job/bench/run_one.py`.
- A re-run only races new or changed candidates and failed shards.
- Code and weights go to the Modal volume `gp-data` under `bench/cand/<hash>/`.

### Simulator

**Current (round A onwards):** Daniel's `devin/1796533325-race-simulator` at **`ae19f08`** (the tip at 01:30 SF).
- `ae19f08` uses the organizers' `cognition-grand-prix-sim` package, pinned at `e91c1b4`. Our copy is gone.
- `ae19f08` includes `1a983df`, which projects wheels near the car's own segment for track limits.
- Applied on top, as `cloud_job/bench/racesim-bots.patch`:
  - the extra-tracks patch (`circuits.py` reads `RACESIM_EXTRA_TRACKS`);
  - the race-bots `race.py`, `__main__.py` and `expert.py` described below, with imports switched to `simulation.grand_prix` and `1a983df`'s `_sl` change ported;
  - the wall-hit debounce.
- **Wall-hit debounce (a bench assumption):** a car pinned against a wall re-collides every 1–3 physics steps.
  - The sim counted each re-collision as a new 20%-damage strike, so a single touch black-flagged the car within 0.2 s.
  - Round 0 (01:15, discarded) showed this: every race failed this way.
  - The bench now counts one wall incident, meaning one strike and 20% damage, per 1 s of continuous touching. That is the same rule the sim already uses for car-to-car contact (`CONTACT_GAP_S`).

**Round 0 (discarded)** used `2b40a40` with the same merge, described below.
- **Why the patch:** at `2b40a40` the race sim is solo-only. Opponents, radar, contact, slipstream, dirty air and the standing start
  moved to `devin/1796536992-race-bots` (`f81927f`), which is 15 commits behind the tip.
- **How it was made:** I merged race-bots into the tip locally (no push). Conflicts in `race.py`, `__main__.py` and the tests took the
  race-bots side. Then I ported the tip's tyre-wear fit (`2b40a40`: 0.0005/m under 8 laps, 0.00022/m from 8 laps,
  load 1.337 + 0.238·min(1, κv²/4)).
- **What came from the tip unchanged:** `camera.py` (including `Look.dataset()` / `Look.sample(style="dataset")`) and the Godot files.
- **One addition:** wall hits are counted separately (`wall_strikes`). The bots branch lumps them into `contact_strikes`;
  `car_contact_strikes` = contact − wall. Both count toward the 5-strike black flag. A wall hit adds 20% damage,
  and a car impact adds 0.04 × closing speed in m/s.
- `bench.py` builds the checkout once in `$INERTIA_WORK/bench_runs/racesim` (`git worktree` at `2b40a40` + `git apply`).

**Camera:** the NumPy renderer (320×240, about 25 ms/frame), not Godot. Godot on Modal CPU runs at about 70 ms/frame, which is too slow for
130 races. The look is `Look.sample(rng, style="dataset")`, applied by patching `Look.sample` in the runner:
- it is the garage dataset's flat look (no kerbs, run-off, walls, clouds or hills; mauve/grey tarmac), jittered per seed;
- I chose it over a fixed `Look.dataset()` so that the 2 seeds also test robustness to small colour shifts;
- the GP2 practice probe showed the real server camera matches the dataset look.

### Hidden-track suite (added 01:30 at the orchestrator's request)

- **What:** solo, 3 laps, the same settings as pace, seed 0. It runs on the 10 `heldout` circuits from the extra-tracks worker (`$INERTIA_WORK/extra_tracks/split.json`).
- **The circuits:** TUMFTM racetrack-database outlines, ×0.08 with widths ×0.155, the same scaling as the 4 public maps. They are Austin, IMS, Melbourne, MexicoCity, Montreal, Nuerburgring, Oschersleben, SaoPaulo, Shanghai and Sochi.
- **Oracle:** re-run on each circuit.
- **Why it matters:** it is our best proxy for the hidden rounds 5–6, and gets its own leaderboard column.
- **Clean run:** finished 3 laps, not retired, fewer than 5 strikes.

### Suites (per candidate: 4 tracks × 2 seeds)

| | pace | race |
|---|---|---|
| cars | ours only | ours + 3 scripted bots, difficulty **hard** (max 6 m/s, racing line, overtake + defend, small noise) |
| laps | 3 (flying laps = 2 and 3) | 10 |
| start | rolling from just behind the line, no lights | standing start, 5 lights, we start **last** (grid slot 4 of 4) |
| pit | window out of reach (no stop) | window laps 2–9; scores only with ≥1 stop and 2 different dry compounds |
| strikes | counted, no black flag, no penalty | 5 strikes (track limits + wall hits + car contacts) = black flag; 3rd track-limit breach = +5 s |
| wear | `wear_scale` 1 (short-race rate: 3 laps < 8) | `wear_scale` 1 (long-race rate) |
| deadline | off (Modal CPU ≠ H100); steps over 50 ms are reported | same |

The bots run at "hard", not the default "medium" (5 m/s), so that starting last means traffic that has to be passed:
our vision drivers average about 5–6.5 m/s.

**Oracle** (pace only): the full-information driver from `fullinfo-vs-vision`, re-measured on this sim because the
wear fit changed grip:
- exact pose, a minimum-curvature line, lateral accel 22, braking 12, edge margin 0.2, pure pursuit;
- the pose is taken from the render call, because the merged sim calls `on_tick` after `drive()`.

### Score

- **Clean** = all 8 races finished, scored and not retired, all 8 pace runs finished, and no errors.
- Clean candidates rank above all others, by **total adjusted race time** (the sum of 8 races, including 5 s penalties).
- Non-clean candidates follow, ordered by number of clean races.
- Pace gap % = mean over the 4 tracks of (mean flying lap / oracle − 1).
- Every candidate is logged to MLflow (`inertia-driver`, run `bench/<name>`, tag `bench_hash`).

## Status at 02:35 SF (usage limit reached; the session stopped here)

**Round A (01:41–02:22 SF): complete.** 15 candidates. Table: `LEADERBOARD.md`. A re-score with fixed extrapolation and partial hidden gaps was started at 02:30 in the background. It also races any newly appended candidates, and may or may not have finished.

| rank | candidate | clean runs: race / pace / hidden | pace gap | hidden-track gap | note |
|---|---|---|---|---|---|
| 1 | d1-g085 | 8/8 · 8/8 · 10/10 (**only fully clean**) | +34.0% | +39.7% | slow |
| 2 | d2-g100 | 7/8 · 8/8 · 10/10 | +13.5% | +18.4% | one black flag: Zandvoort s1 at 0.4 laps, also hit by the mem variants |
| 3 | d2-g100-mem-l16-fast | 7/8 · 8/8 · 10/10 | +7.1% | +13.0% | lap memory, **unpushed** code (789f551) |
| – | gp2-submitted (g0.7) | 7/8 · 8/8 · 10/10 | +60% | +67% | |
| – | gain ≥ 1.15 (d1/d2 g115/g130) | 1–6/8 races | +1 to +7% | | crash in traffic; ⚠ real-risk |
| – | daniel-e9d83a6 | 3/8 · 8/8 · **1/10** | +14% | | precomputed-line driver fails on unseen tracks |

**Provisional recommendation** (gain ≤ 1.0, per the orchestrator):
- **First choice: d2-all at gain 1.0**, with code `25f2d2a7…` (DxMarch/inertia `casimir/main`, pushed). It is clean on every hidden track and 7 of 8 races.
  - Its weights need an HF upload: the d2-all npz `6d845d0e…` with `speed_gain` 1.0.
- **Runner-up: gp2-submitted**, already on HF: crawall/inertia `5d171902b088481f31d748c706a169a6b42cabee` with code `25f2d2a`. It is slow.
- The lap-memory variant is faster but its code is unpushed.

**Left to do:**
- check the re-score's output and the MLflow logging;
- re-run rounds at about 05:00 and 07:00;
- decide whether the "hard" bots are too harsh, since most failures are car contacts and start-grid incidents;
- the 40-char SHA of 25f2d2a, with `git -C inertia rev-parse 25f2d2a`.

**Cost so far:** well under $10 of Modal.

## Who hit whom (round A failures, hard bots), 05:15 SF

`cloud_job/bench/analyze_race.py` (`modal run cloud_job/bench.py::analyze`) replays a race and logs every strike of our car:
- the cause: track limit, wall or car;
- for car contacts, whether we were the rear car, both speeds and laterals, and whether it was the start (first 10 s).

I replayed the 21 failed or damaged races of 11 candidates (d1/d2/d3 variants, gp2-submitted). Raw data: `$INERTIA_WORK/bench_runs/analysis/failures_A.json`.

| strike cause | count | whose fault |
|---|---|---|
| car contact on the start grid, t ≈ 1.0–1.2 s | 15 (in 14 of 21 races) | **bot**: the bot alongside on the last row (0.8 m apart, 0.1 m ahead) converges onto the line and side-swipes us. We are the front car at 1.7–1.9 m/s; the bot is at 2.1–3.5 m/s. One strike in almost every race before anything happens. |
| car contact mid-race, bot behind us | 15 | **mostly bot**: the bot is faster and runs into us (gp2 g0.7 at Silverstone: we are at 3.4–5.1 m/s, the bot at 5.0–5.8). Single impacts add 0.3–0.55 damage, which retired gp2 and d3-heldout-g100. |
| car contact mid-race, we are behind | 8 | **ours**: about equal speeds, typically while passing a "defending" hard bot with 0.2–0.5 m lateral overlap |
| track limits | 35 | **ours** |
| wall hits | 11 | **ours** |

Our own track-limit errors are repeatable:
- d3 variants cut the same Spielberg corner (lap x.33, left side at about 1.15–1.2 m) on many laps.
- d2-g100 / mem-l12-safe at Zandvoort s1 go wide after the start-grid knock, then reach the wall at 0.4 laps.
- d1-g100 at Zandvoort touches the wall just before the pit entry (lateral -0.74 at 1.99 laps). The car gets stuck there, which looks partly like a sim geometry issue.

**Verdict:** the "hard" bots are unrealistic in two ways:
- they almost always take a start-grid strike off us;
- they rear-end slower cars with large damage, because their follow logic only checks cars within 0.4 m laterally.

**Change:** the bench now also races against **normal ("medium") bots** (5 m/s, no defending), suite `racemed`, on 4 seeds for the contenders, and **ranks on those**. Hard-bot results stay visible in their own column.
- The start-grid side-swipe comes from the grid geometry and bot steering, so it may persist with medium bots. We'll see.
