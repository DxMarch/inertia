# Data observations

What we've measured about the dataset, the cameras and the local simulator.
Add new findings here, with how they were measured.

## Cameras

| Camera | Where | Size | Look |
| --- | --- | --- | --- |
| Godot | Competition (portal, qualifying, race), most of the dataset, and our simulator | 320×240 | Soft blotchy textures, thin cream edge lines; no kerbs (the round-1 broadcast cameras show some) |
| CPU renderer | The public simulator, our `--camera cpu`, and the dataset's `race_overtake` shards | 160×120 | Pixelated road, red-and-white kerbs, bright green grass |

- **The broadcast view differs from the onboard one:** the round-1 replay's
  chase and trackside cameras show red-and-white kerbs and scenery (trees,
  stands, fences). The dataset's onboard frames, its four-car `race_godot`
  races included, show none ([SIMULATOR.md](SIMULATOR.md#godot-camera)).
- **Same geometry, different style.** Both cameras use a 100° horizontal field
  of view, 0.20 m height and 8° downward pitch (`simulation/grand_prix/pov.py`,
  and `inertia/perception/cv_planner.py`). The horizon sits at 40–42% of the image
  height in both: rows 95–101 of 240 in Godot, row 51 of 120 locally.
- **Model input is always 160×120.** 320×240 is exactly 2× 160×120, so we
  average Godot frames over 2×2 blocks and use local frames as they are. The
  difference that matters is how each renderer draws the track.
- Our simulator renders either camera at any size (`--size 320x240`).
- The CPU-renderer and `race_overtake` frames come from the same renderer: their mean RGB
  is (92, 111, 137) and (96, 113, 138).

## Image content

- **The top ~40% is sky** and carries nothing useful. Crop at about 35% of the
  height rather than exactly at the horizon, because cars ahead appear right on it.
- **Godot randomises the look per episode, not per circuit** (see
  [Godot palettes](#godot-palettes)): every circuit has green, olive, ochre and sand
  ground, and the tarmac is grey or tinted mauve, violet or brown. Augment colours.
- **The road is the common signal:** darker and less saturated than the ground in
  both renderers. Our baseline `cv_planner` finds road as pixels with R ≈ G ≈ B
  (|R − G| ≤ 23, |B − G| ≤ 26), which tolerates Godot's tints.
- **Other cars** are small red-and-black shapes near the horizon.

## Godot palettes

Measured in December 2026 with `inertia.sim.render.frame_looks` on every 4th frame
of the 36 Godot shards (13,973 frames; `race_overtake` skipped, it is the CPU
renderer). Below the horizon, mid-brightness pixels are split into two colour
clusters; the one with less chroma (max − min channel) is road, the other ground,
and pixels much brighter than the road are edge line. The split works on 91% of
frames; the rest show a single surface.

- **One look per episode.** Within an episode the median distance of a frame's
  road colour to the episode's is 1 RGB unit (ground 4, sky 0); across episodes 17
  (ground 28, sky 21). Episodes of one shard often share a look (all of a shard's
  `recovery` episodes do), leaving 68 distinct looks.
- **Ranges over the 68 looks** (5th, 50th, 95th percentile, RGB):

  | Surface | p5 | p50 | p95 |
  | --- | --- | --- | --- |
  | Tarmac | (75, 73, 80) | (98, 90, 93) | (123, 112, 106) |
  | Ground | (97, 110, 69) | (122, 125, 81) | (171, 147, 98) |
  | Edge line | (171, 166, 159) | (213, 189, 177) | (247, 225, 205) |
  | Sky, top | (51, 109, 159) | (78, 118, 175) | (111, 131, 188) |
  | Sky, horizon | (143, 168, 199) | (156, 176, 205) | (165, 181, 209) |

  Tarmac tint: R − G from −3 to 21, B − G from −23 to 23 (violet to brown); green
  channel 70–117. Ground hue 20° (terracotta) to 117° (green), saturation 0.21–0.54.
  The edge line is cream or pink, not white.
- **`godot-*` palettes** are the medians of the looks grouped by ground hue: ochre
  below 45° (22 looks), olive 45–80° (23), green from 80° (23). `random_palette`
  samples the ranges above with some margin.
- **Texture.** Near-field tarmac (rows 170–240 at 320×240, 0.17–0.37 m ahead) has a
  luminance std of 4.3 but a mean |Laplacian| of only 1.6: soft blotches about
  0.1 m across, little fine noise. Our texture matches it with `mottle=5.5`,
  `mottle_m=0.09`, `tarmac_noise=1`, `blur_px=0.75` (std 4.3, |Laplacian| 1.5).
- **Not reproduced locally:** Godot's sky gradient sits close to the horizon
  (ours spans the whole sky, which the model crops anyway), a sun disc in some
  episodes, and a dark band just outside the edge line in some looks.

## Runoff in Godot frames

We searched every 3rd Godot frame for a third surface: pixels below the horizon
more than 35 RGB units from that frame's road, ground and line colours. Such a
surface covers over 5% of the image in 5.3% of Spa frames and 1.2–2.1% elsewhere.

- **Godot draws wide paved runoff** as a flat, untextured light grey, about
  (137, 135, 132), e.g. `Spa_race_grid` frames 393 and 465. It passes
  `cv_planner`'s grey-road test, and when it fills the near field `frame_looks`
  takes it for road. This is the case that broke `cv_planner` with painted runoff
  locally ([SIMULATOR.md](SIMULATOR.md#findings)).
- Some looks have a dark band just outside the edge line.
- **No kerbs** in the dataset's frames, `race_godot` included. Only the round-1
  replay's broadcast cameras show kerbs, trees, stands and fences.

## `cv_planner` on Zandvoort

`cv_planner` steering on every Zandvoort Godot frame (11,573), at 320×240 and
averaged down to 160×120, against the dataset's steering labels. Absolute error
in radians; labels average 0.08 rad in magnitude.

| Shard (teacher) | Frames | MAE | p90 | Error > 0.1 | Same sign |
| --- | --- | --- | --- | --- | --- |
| `map_reference` (map teacher) | 3,137 | 0.024 | 0.054 | 5% | 92% |
| `recovery` | 1,280 | 0.048 | 0.088 | 9% | 91% |
| `crash_recovery` | 700 | 0.043 | 0.131 | 18% | 77% |
| `corner` (map teacher) | 600 | 0.055 | 0.134 | 19% | 80% |
| `race_grid` | 1,655 | 0.072 | 0.111 | 14% | 71% |
| `race_godot` | 362 | 0.076 | 0.117 | 17% | 59% |
| `race_traffic_tyrewear` | 1,596 | 0.109 | 0.229 | 47% | 59% |
| `demo_vision_lap` | 660 | 0.103 | 0.195 | 50% | 68% |
| `vision_lap` (`cv_planner`) | 1,583 | 0.000 (0.004 at 160×120) | | 0% | |

By the dataset's curvature (|curvature_per_m|, our bands, all shards but
`vision_lap` included): straight < 0.05 /m MAE 0.047, bend 0.05–0.2 /m 0.054,
tight ≥ 0.2 /m 0.061.

- **`vision_lap` was driven by the same `cv_planner`:** ours reproduces its labels
  exactly at 320×240, so those frames are what the race driver sees, and
  `vision_lap` labels are no independent test.
- **Against the map teacher it is close** (0.024 rad); error grows in corners.
- **Traffic is where it disagrees most:** the race teachers steer around cars,
  and `cv_planner` doesn't see them. `demo_vision_lap` is a different camera
  driver, so its labels aren't ground truth either.
- **Resolution doesn't matter:** 160×120 and 320×240 give the same errors.

## Dataset

See [TRAINING.md](TRAINING.md) for the release, shard list and split.

- **Verified:** all 40 shard hashes match `manifest.json`, and the ZIP matches the
  release pinned in the template (SHA-256 and size). The copy on the team's Modal
  volume matches too (December 2026).
- **Skip `race_overtake` images for Godot training:** they are the CPU renderer.
  They are useful for renderer-robust training together with `--camera cpu` data.
- **Steering labels are consistent:** always within ±0.4 rad, centred on 0.
- **Target speed depends on the teacher,** not the track: caps of 3.2
  (`crash_recovery`, `demo_vision_lap`), 4.9 (`race_overtake`), 5.05
  (`race_traffic_tyrewear`), 5.3 (`race_grid`, `race_godot`), 5.4 (`map_reference`, `recovery`, `corner`) and 6.8 m/s
  (`vision_lap`). `vision_lap` sometimes outputs 0. Raw speed labels average
  several different drivers.
- **Measured speeds** are 0–7 m/s.
- **Frame history:** pair rows only within an episode with consecutive ticks.
  `recovery`, `crash_recovery` and `corner` are fully consecutive; the lap
  segments mix 1- and 2-tick steps; race shards are recorded every 2 ticks
  (`race_grid`, `race_traffic_tyrewear`, `race_overtake`) or 8 ticks
  (`race_godot`), so they have no true previous frame.
- **No radar:** only `opponents_ahead` (a count), not the 4-slot radar the driver
  gets in races.
- **Tyres and pits:** tyre wear reaches 0.75 in race shards, and about 25% of race
  frames have `pit_requests` set (the teacher holds the request until it pits).
  Spielberg's race shards contain no pit requests. Tyre wear is NaN in solo shards.

## Local laps

Baseline `driver:Drive` (`cv_planner` steering) on the public simulator's CPU camera, default seed:

| Circuit | Length | Lap | Excursions |
| --- | --- | --- | --- |
| Spielberg | 343 m | 77.0 s | 0 |
| Silverstone | 471 m | 105.5 s | 0 |
| Spa | 560 m | 127.0 s | 0 |
| Zandvoort | 345 m | 78.9 s | 0 |

Portal practice attempts have a 130 s simulated cutoff, so a driver this slow
barely completes a lap at Spa.
