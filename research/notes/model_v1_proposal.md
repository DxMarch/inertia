# Model v1 proposal: camera behaviour-cloning driver

Goal: a first learned driver that beats or matches `cv_planner` on the held-out circuit
(Zandvoort) in open-loop metrics, and can be switched in/out via the weights repo only.
First practice opens 2026-12-05 18:00 PST; this should be trainable in ~1 h of wall-clock.

## Facts that constrain the design (verified)

- **Inference runs single-threaded on CPU.** The official offline check runs with
  `CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`; the template's
  `requirements.txt` is only `numpy`, and SUBMISSION.md says "PyTorch is only needed to fit
  weights". ⇒ NumPy inference, small network, target < 10 ms/step (50 ms deadline includes IPC).
- **Dataset** (verified on Modal volume `gp-data/gp-dataset`, 40 shards, 0 SHA mismatches):
  67,843 Godot frames 240×320. Manifest split: train = Spa, Spielberg, Silverstone; test = Zandvoort.
  Per-shard arrays: `frames, speeds, actions[steer, target_speed], is_recovery, episode_ids, ticks,
  curvature_per_m (unsigned), tyre_wear, pit_requests, has_traffic, opponents_ahead`.
  **No `contexts`/radar/situation in any shard**, so traffic and pit behaviour cannot be learned
  from this data.
- **Labels come from different teachers with different speed policies** (all 4 tracks):

  | segment | teacher | n | target speed p5/50/95 | consecutive ticks |
  |---|---|---|---|---|
  | vision_lap | cv_planner | 7.6k | 0 / 3.6 / 6.8 | partly |
  | demo_vision_lap | demo_vision (did NOT complete laps) | 6.8k | 1.6 / 3.0 / 3.2 | partly |
  | map_reference | map_teacher | 13.1k | 2.1 / 3.9 / 5.4 | mostly |
  | corner | map_teacher (perturbed poses) | 2.4k | 2.6 / 4.2 / 5.4 | n/a |
  | recovery | recovery_map_teacher | 5.8k | 1.8 / 3.1 / 5.4 | yes |
  | crash_recovery | recovery_map_teacher | 2.2k | 3.2 const | yes |
  | race_godot/grid/traffic | race_reference | 17.8k | 2.4 / 5.3 / 5.3 (cap 5.05–5.3) | no (strided) |
  | race_overtake | race_reference | 12.0k | 3.7 / 4.4 / 4.7 | no (strided) |

- Images: horizon at row ~100 of 240; top ~40 % is sky (with a sun-glare blob in some frames).
  Ground colour varies per track (brown, green), asphalt tint varies, glare. Turn directions
  are balanced (~47 % left).
- `cv_planner` open-loop on Silverstone map_reference: steer corr 0.98–0.99. That is the bar.

## Architecture

**Input**
- Crop rows 96–239 (drop sky; keep horizon band), 2×2 average-pool → **72×160×3**, scale to [0,1],
  per-channel normalise with fixed constants.
- Single frame only in v1. (Race shards have no consecutive ticks, and `previous_frame` adds
  inference cost; motion can come in v2.)
- **No measured-speed input in v1.** Reason: in rollout data target ≈ measured speed, so the net
  can learn to copy speed (causal confusion) and then never accelerate from a standstill at the
  start. Speed is used only outside the net (braking/accel smoothing in the driver).

**Trunk** (≈ 17 M MAC, est. 3–6 ms NumPy single thread; to be measured)
```
conv5x5 s2  3→24  + BN + ReLU   → 34×78
conv3x3 s2 24→32  + BN + ReLU   → 16×38
conv3x3 s2 32→48  + BN + ReLU   →  7×18
conv3x3 s1 48→64  + BN + ReLU   →  5×16
flatten (5120) → dropout 0.3 → fc 128 + ReLU
```
Flatten (not global pool) keeps lateral position information, which steering needs.
BN is folded into conv weights at export.

**Heads** (from the 128-d feature)
- **Per-teacher action heads**: 5 teachers × (steer, speed) = 10 outputs; loss only on the head of
  the row's teacher. Steering as `0.4·tanh(·)`, speed as `8·sigmoid(·)`.
  At inference use the **map_teacher** head (privileged map planner, completes laps, 5.4 m/s cap).
  Other teachers still shape the shared trunk (more road-geometry supervision) without their
  inconsistent speed policies polluting the head we use.
- **Auxiliary curvature head**: predict `log1p(curvature_per_m)` (unsigned) — cheap extra geometry
  supervision, also usable later as a speed-limit signal.

**Loss**: Huber on steer (weight 1, in units of 0.4 rad) + Huber on speed (weight 0.5, units of
8 m/s) + 0.2 × curvature MSE. Recovery frames are kept (they are the anti-drift signal).

## Data

- Train: all segments of Spa/Spielberg/Silverstone **except `demo_vision_lap`** (teacher never
  completed a lap ⇒ untrustworthy labels). ≈ 46 k frames.
- Validation/test: Zandvoort, all segments, reported per segment, map_teacher head vs
  map_teacher labels; plus cv_planner on the same frames as the baseline.
- Sampling: balance by teacher so map_teacher+recovery rows are ≈ 50 % of each batch.
- Preprocess once on Modal CPU: crop+pool all shards into one uint8 array
  (≈ 68 k × 72×160×3 ≈ 2.3 GB) + label table, saved to the volume.

**Augmentation** (the hidden circuits are the real test)
- Horizontal flip with steer negated (p = 0.5).
- Colour: per-image brightness/contrast/saturation jitter, hue shift, *and* per-channel gain;
  random grayscale (p = 0.1). Aim: don't key on brown vs green ground or asphalt tint.
- Gaussian noise, slight blur, random sun-glare blob, small vertical shift (±3 px, i.e. pitch
  jitter); no horizontal shift (it would change the implied lateral offset without relabelling).

## Training

- Modal, single L4/A10G (net is tiny; H100 is waste), AdamW lr 2e-3 cosine, wd 1e-4,
  batch 256, ~25 epochs, mixed precision. Expect < 15 min.
- Track the best epoch by Zandvoort map_reference steer MAE. Note: selecting on the test track
  leaks a little; acceptable for v1, will be called out.

## Export & driver integration

- Export to `inertia.weights.npz` (folded BN, float32) + `driver_config.json`.
- New `participants/learned_policy.py` with NumPy inference (im2col via `sliding_window_view`
  + matmul, like the template's `gpu_policy`).
- `baseline.Driver` gets `policy: "cv" | "learned"` in `driver_config.json`; default stays "cv"
  if the weights file is absent. Keeps existing behaviours: speed cap, lost-road fallback, grip
  scaling, rule-based pit logic.
- Speed smoothing: limit target-speed change per step; never below `lost_speed`.
- Safety: if the net output is non-finite, fall back to cv_planner for that step.

## Verification

1. Open-loop Zandvoort table: steer MAE / corr / sign agreement and speed MAE, per segment,
   learned vs cv_planner.
2. Latency: p50/p99/max of `drive()` with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, 2 k frames.
3. Startup: import + construct + `load()` time.
4. Clean-checkout smoke test (`git archive` + `env -i`), as for the baseline.
5. Real closed-loop test only via portal practice.

## Known risks

- Open-loop BC suffers compounding error; mitigated by recovery shards, not solved. DAgger needs
  the simulator (or practice captures, if the portal exposes frames).
- No traffic awareness in v1.
- Teacher-conditioned heads: the map_teacher head is trained on ≈ 21 k frames only.

## Changes after review (Opus subagent, 2026-12-05)

- **Dropped all 4 `race_overtake` shards**: legacy NumPy renderer at 120×160 (manifest `renderer: numpy`).
- **Dropped 1,851 stalled-car rows** in Silverstone_vision_lap (speed 0, target 0, same frame), which
  would have taught "see road → stop".
- **One shared steering head** trained on all kept teachers (steering gain ≈ 0.40–0.42 rad per unit
  curvature for map_teacher, cv_planner and race_reference). Per-teacher heads only for **speed**;
  inference uses the map_teacher speed head. Otherwise the inference steering head would never see
  recovery_map_teacher's corrective steering.
- Steering labels clipped to ±0.39 before the `0.4·tanh` output.
- Driver: `policy` in `driver_config.json` (default `cv`); learned output goes through the same
  1.5–5.4 m/s clamp, falls back to cv_planner on non-finite output, steering EMA 0.5 + 0.25 rad/step
  rate limit (the teacher itself changes steering by 0.14 rad/tick at the median, so limits stay loose).
- Final epoch, no best-epoch selection on Zandvoort. The shipped model is retrained on **all 4 tracks**
  with the same epoch count (Zandvoort is round 4).
- Measured speed stays out of the network (copy risk confirmed on Godot race shards: target − measured
  median exactly 0.00).
