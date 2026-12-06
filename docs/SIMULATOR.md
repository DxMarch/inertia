# Local simulator extensions

`inertia/sim/` builds on the organizers' public simulator (`simulation.grand_prix`,
pinned in `pyproject.toml`) for things `gp-sim lap` can't do. It is development
tooling: race-time code must never import it.

| Module | Adds |
| --- | --- |
| `circuits.py` | Procedural circuits (`random:<seed>`) calibrated to the bundled four, and `TrackAssets` for any circuit |
| `render.py` | A track texture that follows per-point widths and can paint runoff surfaces; palettes (`local`, `godot-*`, `random`) fitted to Godot frames; `frame_looks` and `measure` to measure frames |
| `expert.py` | A map-aware teacher: pure pursuit plus a curvature speed profile. Labels data and gives a reference lap time |
| `lap.py` | `run_lap` with circuits, palettes or the Godot camera, 320×240 frames, start offsets, driver latency, traces and teacher labels |
| `godot/` | A recreation of the race server's Godot 4.6.3 onboard camera, below |
| `__main__.py` | The `python -m inertia.sim` command line, below |

## Commands

```sh
uv run python -m inertia.sim lap --track random:7 --palette godot-green --size 320x240
uv run python -m inertia.sim bench --tracks all,random:0-19 --jobs 8          # cv_planner on 24 circuits
uv run python -m inertia.sim bench --tracks all,random:0-19 --teacher         # reference laps
uv run python -m inertia.sim preview --track random:7 --palette random --out preview.png
uv run python -m inertia.sim record --tracks random:0-49 --palette random --out data/sim/
uv run python -m inertia.sim godot-install                                    # once, for --camera godot
uv run python -m inertia.sim lap --track spa --camera godot --style race --size 320x240
```

`lap` and `bench` load a policy like `gp-sim lap` (`--policy`, `--entry-point`,
`--weights-dir`) and print one JSON summary per lap, including `drive_ms`
(p50, p99, max wall-clock per `drive` call). `record` saves teacher laps as
`.npz` files with the dataset's field names (`frames`, `speeds`, `actions`,
`curvature_per_m`, `episode_ids`, `ticks`) plus `lateral_m`. Keep them out of git.

## Fidelity to `gp-sim lap`

Same physics, runoff surfaces, collisions and track-limit rule. A lap counts
once the car has covered the circuit's length, so it also works from an offset
start. Our driver laps Spielberg in 77.06 s here and 77.02 s in `gp-sim lap`.
Differences, all deliberate:

- **Road width.** The public renderer draws every circuit at its mean width; the
  physics uses per-point widths (0.55–1.33 m at Spa, 0.59–1.29 m at Zandvoort). Our
  texture follows the physics, so the camera shows the real track limits.
- **Palettes.** `local` matches the public renderer's colours. `godot-green`,
  `-olive` and `-ochre` are fitted to the dataset's Godot frames
  ([DATA.md](DATA.md#godot-palettes)): tinted tarmac, cream edge lines, no kerbs,
  and soft 0.09 m blotches (`mottle`) instead of per-texel noise. Godot picks a
  look per episode, so they are three typical looks, not one per circuit.
  `random` samples the measured ranges of colours and adds noise, blur, kerbs and
  runoff for training. The sky gradient still differs (Godot's sits near the horizon).
- **Runoff.** With `runoff` on (part of `random`), asphalt, gravel and concrete
  runoff are painted instead of grass. Wide asphalt runoff (Spa) looks like road
  to a grey-pixel road detector.

## Godot camera

The race server renders the onboard view with Godot 4.6.3-stable under `xvfb-run`
(the template's old practice instructions: `get_godot.sh`, `GODOT_BIN`).
`inertia/sim/godot/` rebuilds that camera from what the public repos show:

- `project/` is a Godot project. Python starts it, sends the scene once over a
  local socket and then a pose per frame; it renders with the compatibility
  (OpenGL) renderer and returns RGB. On CPU (llvmpipe) a 320×240 frame takes
  about 35 ms, so a lap takes under a minute.
- `scene.py` builds the meshes: road, painted lines and verge from the centreline
  and per-point widths; in the `race` style also runoff bands with red-and-white
  kerbs from the circuit's runoff map, barriers by type, catch fences,
  grandstands and trees. Each episode's look (colours, sun, noise seed) comes
  from the camera seed.
- `camera.py` mirrors the private API: `open_camera(centerline_widths, config)`
  with `render(x, y, yaw)`, and `GodotRaceCamera(track, config, colors,
  pit_lane, car_dimensions=...)` with `render(snapshot, idx)`, which draws the
  other cars as small open-wheel models.

`GODOT_BIN` overrides the installed binary, as in the private simulator. The
Godot tests skip when Godot or `xvfb-run` is missing (CI has neither).

**Styles.** `dataset` matches the garage dataset's Godot frames: the private
time-trial camera only receives the centreline and widths, and its frames show
no kerbs, runoff or scenery. `race` adds what the race-1 server shows (kerbs in
corners, trees, stands, fences). Which of the two the time-trial camera now
uses is unknown.

**Calibration.** The dataset's perturbed samples (episodes −1 to −3 of every
`map_reference` shard) can be replayed exactly: the same seeded draws reproduce
every recorded speed and teacher action with zero error. That gives the true pose
of 2,400 Godot frames per circuit, over three camera seeds. Rendering the same
poses with the episode's measured colours:

| Circuit (episode) | Pixels in the same class (road, ground, line) | Road IoU |
| --- | --- | --- |
| Spielberg (−1) | 96.3% | 0.96 |
| Spa (−2) | 95.8% | 0.96 |
| Silverstone (−3) | 96.4% | 0.97 |
| Zandvoort (−1) | 91.6% | 0.91 |

- **Camera.** Lines back-projected from real frames fit a 0.225 m camera height
  with the documented 100° horizontal FOV and 8° pitch (horizon at row 101.5,
  predicted 101.1). The documented 0.20 m leaves the road 10% too wide, as if
  the camera sits 0.20 m above a car origin raised to axle height.
- **Lines.** The painted line is about 0.055 m wide and ends at the track edge,
  followed by a 0.025 m strip of flat, slightly lighter tarmac.
- **Texture.** Tarmac blotches match a 2-octave simplex noise tiled every 1.2 m
  at ±0.05: near-field std 4.3 grey levels and 21 px correlation length, as in
  the real frames. Ground blotches are metre-scale.
- **Not matched:** the per-seed colours (we sample the measured ranges), the
  sun's exact size, the dark grass patches near the camera at Zandvoort, and the
  car model's details.

`cv_planner` laps Spielberg in 61.9 s on the Godot camera (`dataset` style,
320×240), against 77.1 s on the CPU renderer: the Godot look is easier for it.
On the `race` style it fails: 0.74 m/s on average and a cutoff halfway round, with
one track-limit strike. Kerbs and paved runoff break its grey-pixel road test, as
on the CPU renderer. If the race server's onboard view looks like the `race` style,
this is our biggest risk.

## Procedural circuits

`random:<seed>` builds a circuit corner by corner: 10–21 corners of 30–170°,
some turned the other way so the lap turns 360° overall, arc radii 1.4–8 m, curvature
smoothed over 3 m, straights in between. Layouts are rejected if they turn
tighter than 1.2 /m, fold the inside edge, or pass within 4.2 m of themselves.
Half of them run clockwise; the start is on the straightest 30 m. Runoff and
barriers are randomised per section.

Compared with the bundled circuits (curvature smoothed over 3.2 m):

| | Bundled four | `random:0-99` |
| --- | --- | --- |
| Length | 343–560 m | 300–565 m |
| Half-width | 0.55–1.39 m | 0.6–1.3 m |
| Direction | all clockwise | 46% clockwise |
| Corners (curvature > 0.15 /m) | 8–15 | 4–16, mean 10 |
| Mean curvature | 2.8–4.7 °/m | 0.8–6.0, mean 2.5 °/m |
| Peak curvature | 0.55–0.74 /m | 0.23–0.74, mean 0.44 /m |

Generating a circuit takes about 0.1 s; painting its texture about 1.5 s.

## Findings

`bench` over the bundled four and `random:0-19` at 160×120 (December 2026):

| Driver, palette | Valid laps | Mean speed | Lap time vs teacher |
| --- | --- | --- | --- |
| Teacher (map-aware), `local` | 24/24 | 6.27 m/s | 1.00 |
| `cv_planner` (`driver:Drive`), `local` | 24/24 | 4.49 m/s | 1.28–1.49×, median 1.40× |
| `cv_planner`, `random` (one palette per circuit) | 13/24 | 3.88 m/s | — |

- **`cv_planner` generalises to new layouts.** It finished every procedural
  circuit without a track-limit excursion. Layout alone isn't what threatens
  us on the hidden circuits; the camera's look may be.
- **Speed is the gap.** The teacher, which runs about 4.5 m/s² lateral and
  3.5 m/s² braking, is 40% faster everywhere, and its laps are valid too. A
  speed controller tuned against it is the cheapest gain.
- **The look changes lap times.** Spa laps in 132 s with our per-point-width
  texture, 127 s in `gp-sim lap` (mean width) and 103 s with the first, estimated
  `godot-ochre` (no kerbs, soft texture).
- **Painted runoff breaks `cv_planner`.** With random palettes, all 11 failed
  laps (4 collisions, 2 cutoffs, 5 track-limit strikes) had runoff surfaces
  painted, against 4 of the 13 valid ones; kerbs, blur, colours and noise showed
  no pattern. Grey asphalt and concrete runoff pass its grey-pixel road test.
  **Godot draws wide paved runoff** as flat light grey (DATA.md,
  [Runoff in Godot frames](DATA.md#runoff-in-godot-frames)), so the race camera
  has this problem too: the road detector needs more than colour.
- **Latency is small.** `cv_planner` takes 2 ms p50 and under 7 ms p99 per
  call on one CPU core, at 160×120 and at 320×240.

## Next steps

- Compare the Godot `race` style with portal practice frames, and tune it.
- Recreate the rest of the race server: practice and qualifying scoring
  (two timed laps, 130 s cutoff), and the race mechanics (pit lane, tyres,
  slipstream, damage).
- Train on `record` output from random circuits and palettes, alongside the
  Godot dataset, and evaluate on unseen seeds (a stand-in for hidden circuits).
- DAgger: let our model drive (`run_lap` with a policy and `record=True`); the
  trace's `teacher_steer` and `teacher_speed` label every frame it visits.
- Port `PovCamera.render` to batched PyTorch if rendering becomes the bottleneck
  (see [IDEAS.md](IDEAS.md#render-the-local-simulator-on-the-gpu)).
