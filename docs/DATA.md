# Data observations

What we've measured about the dataset, the cameras and the local simulator.
Add new findings here, with how they were measured.

## Cameras

| Camera | Where | Size | Look |
| --- | --- | --- | --- |
| Godot | Competition (portal, qualifying, race) and most of the dataset | 320×240 | Soft textures, thin white edge lines, no kerbs |
| CPU renderer | Local `gp-sim` laps and the dataset's `race_overtake` shards | 160×120 | Pixelated road, red-and-white kerbs, bright green grass |

- **Same geometry, different style.** Both cameras use a 100° horizontal field
  of view, 0.20 m height and 8° downward pitch (`simulation/grand_prix/pov.py`,
  and the template's `participants/cv_planner.py`). The horizon sits at 40–42% of the image
  height in both: rows 95–101 of 240 in Godot, row 51 of 120 locally.
- **Model input is always 160×120.** 320×240 is exactly 2× 160×120, so we
  average Godot frames over 2×2 blocks and use local frames as they are. The
  difference that matters is how each renderer draws the track.
- The local simulator could render 320×240 through `TimeTrialConfig.image_width`
  and `image_height`, but the solo `lap` command doesn't expose them, and the style stays the same.
- The local and `race_overtake` frames come from the same renderer: their mean RGB
  is (92, 111, 137) and (96, 113, 138).

## Image content

- **The top ~40% is sky** and carries nothing useful. Crop at about 35% of the
  height rather than exactly at the horizon, because cars ahead appear right on it.
- **Ground colour depends on the circuit** in Godot: green at Spielberg, olive at
  Silverstone, orange-brown at Spa and Zandvoort, sometimes changing within a lap.
  Hidden circuits may look different again, so augment colours.
- **The road is the common signal:** dark grey against lighter ground in both
  renderers. The template's `cv_planner` found road as pixels with R ≈ G ≈ B.
- **Other cars** are small red-and-black shapes near the horizon.

## Dataset

See [TRAINING.md](TRAINING.md) for the release, shard list and split.

- **Verified:** all 40 shard hashes match `manifest.json`, and the ZIP matches the
  release pinned in the template (SHA-256 and size).
- **Skip `race_overtake` images for Godot training:** they are the CPU renderer.
  They are useful for renderer-robust training together with local solo-lap data.
- **Steering labels are consistent:** always within ±0.4 rad, centred on 0.
- **Target speed depends on the teacher,** not the track: caps of 3.2
  (`crash_recovery`, `demo_vision_lap`), 4.9 (`race_overtake`), 5.05
  (`race_traffic_tyrewear`), 5.3 (`race_grid`, `race_godot`), 5.4 (`map_reference`, `recovery`, `corner`) and 6.8 m/s
  (`vision_lap`). `vision_lap` sometimes outputs 0. Raw speed labels average
  several different drivers.
- **Measured speeds** are 0–7 m/s. `Silverstone_vision_lap` has about 1,850 rows
  of a stalled car (speed 0, target 0) that would teach the model to stop; training drops them.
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

Classical planner [tuning validation](TRAINING.md#classical-planner-tuning)
with the public CPU simulator, camera seed 2 and a 130 s cutoff. Both presets
finished all four laps with zero track-limit excursions.

| Circuit | Untuned | Tuned |
| --- | ---: | ---: |
| Spielberg | 77.11 s | 60.41 s |
| Silverstone | 105.47 s | 83.29 s |
| Spa | 126.93 s | 99.85 s |
| Zandvoort (held out) | 78.58 s | 62.36 s |
| **Total** | **388.09 s** | **305.91 s** |

The tuned planner reduced total lap time by 21.2%. These results do not cover
the official Godot camera, traffic, tyres or pits; check in portal practice.
