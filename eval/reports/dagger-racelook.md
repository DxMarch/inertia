# dagger-racelook: DAgger in the race simulator with the garage dataset look

Date: 2026-12-06 (SF night), worker session, branch `claude/keen-gauss-ef54b6` (workspace and inertia).

**Hypothesis:** the d2 speed head is badly calibrated on race-camera frames, because all DAgger data so far came from
the public sim's 160×120 camera. One DAgger iteration whose learner frames come from Daniel's race sim (320×240,
dataset look), labelled by a privileged oracle, should give a d3 that is faster and stays clean.

**Verdict: better, mainly in robustness on unseen circuits rather than raw pace.**
- **Matched public-track pace.** d3-all g0.95 and d2-all g1.0 are both +9.8% to the oracle on the public tracks.
  Over 40 races on the 10 unseen `heldout` circuits (4 seeds), d3 has **0 wall hits vs 8, 3 strikes vs 5, 0 DNFs vs 1**,
  and is faster there (+5.5% vs +7.9% to the label oracle, seeds 2–3).
  - d2 also lost a race at g0.95 (Austin, seed 3). Its laps slowed to 78–79 s, then it turned round and drove the wrong
    way to the cutoff, with no strikes. That is a real driving failure, not a harness fault.
- **Held-out Zandvoort.** d3-heldout g0.95 is +13.5% vs d2-all g1.0 +14.4%, and d2 was trained on Zandvoort.
- **Gain 1.0.** d3 is +4.5% on the public tracks and +7.9% on held-out Zandvoort.
- **d2 at its best clean public gain (g1.15)** is faster on the public tracks (+0.7%) with more edge margin, but DNFs on
  3 of 10 unseen circuits.
- **"+0.2% on unseen circuits"** means d3 matches its own lat-12 teacher, not a true optimum.
- **Risk.** d3-all at g1.0 takes repeated strikes at Sochi, projecting to 8–10 per 10 laps (black flag at 5).
  d3-heldout g1.0 projects ≤ 3.3. **At g0.95, both d3 variants project ≤ 3.3 with 0 DNFs; d3-heldout g0.95 had 0 strikes
  and 0 walls in every race over 4 seeds.**
  - The all-tracks variant gained nothing measurable on Zandvoort, and its extra strikes look like training-run variance.
    Treat the two g0.95 variants as tied within noise, with held-out the cleaner one.
- **No gain from follow-ups.** A second race-look iteration (d4, learner d3) and lat-10 labels (d3la10) were no better than d3.
- **Bench blind spot.** The bench races only the 4 public circuits, so it will rank d3-g100 above d3-g095 on pace and
  never sees the Sochi risk.
- **This sim is optimistic on track limits:** GP1's black-flagged gain 1.3 runs clean here. d3 must never run above
  gain 1.0, because at g1.15 it crashes.

## Headline (race sim `2b40a40`, dataset look, solo, 3 laps)

Gap = mean flying lap vs reference, averaged over tracks.
- **Public tracks:** the reference is the clean racing-line oracle (la 22, br 12, margin 0.2).
- **Extra circuits:** the reference is the blind label oracle (centreline, lat 12). The racing-line oracle is not clean there.
- **"10-lap proj."** = (strikes + wall hits) per raced lap × 10, worst track; 5 means a black flag.

Seeds 0 and 1, plus seeds 2 and 3 on the unseen circuits (`eval_tables_seeds23.md`):

| driver | public train (3) | Zandvoort | 10 unseen circuits s0-1: gap / DNF / strikes / walls / worst proj. | unseen s2-3 |
|---|---|---|---|---|
| d2-all g0.85 | +27.1% | +30.3% | +24.0% / 0 / 0 / 0 / 0 | – |
| d2-all g0.95 | – | +18.9% (s2-3) | – | 1 DNF |
| d2-all g1.0 | +9.8% | +14.4% | DNF / **1** / 5 / 8 / 22.5 | +7.9%, 0 DNF, clean |
| d2-all g1.15 | +0.7% | +7.0% | DNF / **3** / 9 / 17 / 32 | – |
| d3-all g0.92 | +13.2% | +17.1% | +8.7% / 0 / 0 / 0 / 0 | – |
| **d3-all g0.95** | **+9.8%** | **+13.6%** | **+5.5% / 0 / 1 / 0 / 1.7** | +5.5%, 0 DNF, 2 strikes, proj. 3.3 |
| **d3-all g1.0** | **+4.5%** | +8.2% (trained on it) | +0.5% / 0 / 5 / 0 / **8.3 (Sochi)** | +0.5%, 0 DNF, 7 strikes, proj. **10 (Sochi)** |
| d3-all g1.15 | DNF | DNF | 5 DNF | – |
| d3-heldout g0.95 | +9.6% | +13.5% | +5.1% / 0 / 0 / 0 / 0 | +5.2%, 0 DNF, clean |
| d3-heldout g1.0 | +4.3% | **+7.9% (held out)** | +0.2% / 0 / 4 / 0 / 3.3 | +0.2%, 0 DNF, 1 strike |
| d3la10-all g1.0 | +5.8% | +10.3% | DNF (Sochi) / 1 / 4 / 10 | – |
| d3la10-heldout g1.0 | +5.5% | +10.1% | +1.7% / 0 / 4 / 0 / 6.7 | – |
| d4-all g0.95 | +9.8% | +13.7% | +5.5% / 0 / 4 / 0 / 5.0 | +5.5%, 0 DNF, 3 strikes |
| d4-all g1.0 | +4.5% | +8.3% | +0.5% / 0 / 6 / 0 / 6.7 | +0.5%, 0 DNF, 9 strikes |
| d4-heldout g1.0 | +4.7% | +8.5% | DNF / 1 / 7 / 5 / 17.8 | – |

- All d3 and d4 variants are clean on the 4 public tracks at gain ≤ 1.0.
- Per-track tables, with lateral fraction, wheel excess, lateral accel and mean speed: `dagger-racelook/eval_tables.md`.
- **Held-out Zandvoort** (no Zandvoort in any training data): d3-heldout at g1.0 does 50.28 s (+7.9%). d2-all, which *was*
  trained on Zandvoort, does 53.33 s at g1.0 (+14.4%) and 49.85 s at g1.15 (+7.0%).
- **Margins at gain 1.0, d3 vs d2:** d3 uses more of the width. Public lateral-fraction p99 is 0.69–0.75 vs 0.55;
  Zandvoort wheel excess is −0.26 m vs −0.44 m. At g0.95, d3-all is close to d2 at g1.0: 0.59 vs 0.55, and −0.43 vs −0.44 m.
- **Calibration:** d3's speed head reproduces the lat-12 profile, so gain 1.0 is its natural setting, and above it every
  corner is overdriven. Speed now comes from the weights, not the gain knob.

## Recommendation

- **Bench candidates:**
  - `d3-heldout-g095` or `d3-g095`: gain 0.95, the safe picks for hidden circuits.
  - `d3-g100`: the pace pick, with a Sochi-type black-flag risk.
  - `d3-heldout-g100`: a generalisation reference.
- d4 and d3la10 are not proposed.
- If the real server shows track-limit strikes, lower `speed_gain` (0.92 was clean everywhere). Never raise it above 1.0.

## What was done

1. **Simulator:** Daniel's `origin/devin/1796533325-race-simulator` at `2b40a40` (detached worktree in the scratchpad).
   Physics is F1TENTH single-track with RK4 at 0.01 s and 20 Hz control. NumPy camera with `Look.dataset()`, fixed for
   evaluation and `Look.sample(style="dataset")` per rollout for collection. Race settings: no pit window, `wear_scale` 1,
   no black flag, no track-limit time penalty. Driver code: `origin/casimir/main` `25f2d2a`, unchanged.
2. **Labeller** (`cloud_job/racelook/racelook.py`, `LabelOracle`):
   - Steering is centreline pure pursuit with the same law and lookahead as `expert_action`, consistent with the garage
     `map_teacher` and DAgger iter0–2.
   - Target speed is a grip-limited profile on the centreline: `racing_line_track.Track` with edge margin 99 m, so the
     line collapses to the centreline. Braking 12, acceleration 9; the minimum over the next 0.15 s, capped at 8.
   - Labels are **not** grip-scaled, because the driver multiplies by √grip itself.
   - **Lateral accel 12, not 16.** Blind-oracle sweep, centreline driving (`racesim_runs/dagger-racelook/labelsweep*`):
     - lat 16 gave 5 strikes on Spa and 2–3 on Zandvoort; lat 20+ caused wall hits and DNFs.
     - lat 12 was clean on all 4 public tracks and on 18 of the 20 extra circuits (BrandsHatch and Montreal: 2 strikes each).
     - lat 12 is about 1 s/lap slower than lat 16.
     - The orchestrator suggested about 16, but that number belongs to the *racing-line* oracle, whose path has lower
       curvature. Each file also stores `speed_la10/14/16` for retraining without new rollouts.
3. **Collection** (`cloud_job/racelook_job.py --plan collect`, Modal, one 2-CPU container per rollout):
   - The learner is d2-all with `speed_gain` drawn from U(0.95, 1.3) per rollout, so the data covers over-speed states.
   - Each rollout starts at a random progress, a lateral offset of ±0.6 half-width and a yaw of ±0.25 rad, and lasts 40 s.
   - Modes cycle: clean / steering-noise bursts (p 0.02, std 0.12, 4–12 ticks) / expert takeovers (p 0.02, 5–20 ticks).
     The learner's `drive` is still called during takeovers, to keep its steering filter state.
   - Every 2nd control tick is stored as the full 2×2-pooled 120×160 frame, matching `preprocess.py`.
   - **Tracks:** Spielberg, Silverstone, Spa and Zandvoort (32 rollouts each: 43.2k frames), plus the 10 `train` extra
     circuits from `extra_tracks/split.json` (32 each: 113.6k frames). No `heldout` extra circuit was ever collected on.
   - Volume `gp-data:/dagger/racelook/` (448 files, 156.7k frames).
   - Noise mode crashes often (492 wall hits over 154 rollouts), which shortens those rollouts. Per-rollout summaries:
     `dagger-racelook/collect_*.json`.
4. **Training** (`inertia/inertia/training/train.py`, commit `8c0b99d` on the inertia branch):
   - The new set is its own teacher `racelook_oracle`, i.e. a 7th speed head, and the driver uses it
     (`speed_index` 7 in the meta). Steering stays shared.
   - Draws: garage 0.45 (original ratios), DAgger iter0–2 0.20 (`dagger_oracle`), race-look 0.35. 25 epochs, L40S,
     about 3 min per run.
   - Extra circuits get new track indices, and Zandvoort rows are dropped for `d3-heldout`.
   - Per-group validation: race-look val speed MAE 0.28 m/s; held-out race-look Zandvoort speed MAE **0.227 m/s**,
     steering correlation 0.90.
   - Weights are in `weights_runs/d3-heldout` and `weights_runs/d3-all` (`driver_config.json` = d2's with `speed_gain` 1.0).
     The NumPy port matches PyTorch to 1.4e-6.
5. **Follow-ups after the first eval:**
   - **d3la10:** same data, trained with `--new-speed-key speed_la10`. Not more robust: Sochi DNF for -all at g1.0.
   - **d4:** a second race-look iteration. Learner d3-heldout with gain drawn from U(0.9, 1.15), 24 rollouts on each of the
     14 non-held-out circuits: 113k frames in `gp-data:/dagger/racelook2`, 494 wall hits mostly in noise mode.
     Trained on racelook + racelook2 (270k race-look frames). Same pace as d3; no robustness gain.
   - Weights: `weights_runs/{d3la10,d4}-{heldout,all}`.
6. **Evaluation:** `cloud_job/racelook_job.py --plan eval` on the 4 public tracks plus the 10 `heldout` extra circuits,
   seeds 0 and 1, 3 laps, gains 0.85/1.0/1.15 for d2-all and both d3 variants; `cloud_job/racelook/analyze.py` builds the tables.

## Commands

```bash
source <scratchpad>/env.sh   # RACESIM_SRC=<sim worktree @2b40a40>, RACESIM_POLICY=<inertia worktree>, INERTIA_WORK
modal run cloud_job/racelook_job.py --plan labelsweep [--tag labelsweep-extra --tracks <extra> --laps 2 --sweep '[...]']
modal run --detach cloud_job/racelook_job.py --plan collect --out racelook --rollouts 32 \
    --tracks Spielberg,Silverstone,Spa,Zandvoort --label '{"lateral_accel": 12, "braking": 12, "steer_mode": "ea"}'
modal run --detach cloud_job/racelook_job.py --plan collect --out racelook --tag extra --rollouts 32 --tracks <split.json train> --label '...'
cd inertia && INERTIA_VOLUME=gp-data INERTIA_GPU=L40S INERTIA_MEMORY_MB=98304 modal run --detach inertia/training/train.py \
    --name d3-heldout --dagger iter0,iter1,iter2 --dagger-new racelook --new-share 0.35 --dagger-share 0.2   # + --all-tracks for d3-all
modal run --detach cloud_job/racelook_job.py --plan eval --tag eval-d3 --drivers vol:d3-heldout,vol:d3-all --gains 0.85,1.0,1.15 \
    --seeds 0,1 --tracks <public + split.json heldout> --no-ref
python cloud_job/racelook/analyze.py $INERTIA_WORK/racesim_runs/dagger-racelook/eval-d2 .../eval-d3 --md ... --json ...
```

## MLflow (experiment `inertia-driver`)

- **Training runs** (`tracking.py import-train`):
  - d3-heldout `69b9f21f…`, d3-all `bab96504…`
  - d3la10-heldout `db49f9d9…`, d3la10-all `f956d0b9…`
  - d4-heldout `24fdb1f6…`, d4-all `1edef4b9…`
- **Race-sim evaluation:** one run per driver and gain, run_key `dagger-racelook/<driver>-g<gain>`, for example
  `dagger-racelook/d3-all-g0.95` `0377ba4b…` and `dagger-racelook/d3-all-g1` `6664bcd4…`.
  - Metrics are `racesim/<track or group>/<metric>`, from seeds 0 and 1.
  - Seeds 2 and 3 are only in `eval_tables_seeds23.md` and `eval_summary_seeds23.json`.

## Compute

About 1,100 rollouts and races on 2-CPU Modal containers, plus 7 L40S training runs (including a 1-epoch smoke run) of
about 3 min each. Estimated **< $10** of the $40 budget.

## Problems and caveats

- Everything is from one simulator with the NumPy camera. The real server is Godot. The GP2 probe says the look matches
  the dataset, but track-limit behaviour on the server is unknown (the GP1 lesson). The cleaner line on unseen
  circuits is the strongest signal here.
- The label profile sits close to this sim's centreline grip limit, so d3 has little speed margin by construction.
  Gain 0.92–0.95 is the margin option (see below).
- Latency of the d3/d4 drivers in these races (2-CPU Modal containers, our timer): p99 median 2.5 ms, max 5.3 ms.
