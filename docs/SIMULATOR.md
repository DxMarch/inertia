# Our simulator

`inertia/sim/` is our recreation of the organizers' private race server: the
race server's Godot onboard camera, a solo race with tyres, a pit lane and
damage, plus procedural circuits and a map-aware teacher for training data. Run
it with `uv run python -m inertia.sim`. It is development tooling: race-time code
must never import it.

The organizers also publish a simulator,
[`cognition-grand-prix-sim`](https://github.com/Zakee47/cognition-grand-prix-sim/tree/e91c1b4f0de0121402864c60c7b5cb87870888aa)
(pinned in the `dev` group). It runs solo laps with a CPU camera that looks
nothing like the race's, and has no pits, tyres or opponents. We don't use its
`gp-sim lap` command; we use it as a library for the f1tenth physics, the four
public circuits, runoff surfaces and the policy types (`Observation`, `Action`),
which the official runner also uses.

| Module | Adds |
| --- | --- |
| `godot/` | A recreation of the race server's Godot 4.6.3 onboard camera, below |
| `lap.py` | `run_lap`: solo laps with the public physics and lap rules, on any circuit, with start offsets, driver latency, traces and teacher labels |
| `grand_prix.py`, `tyres.py`, `pit.py` | A solo race with tyres, a physical pit lane and damage, below |
| `video.py` | An MP4 of a race: the onboard view beside a map, timing, tyres, damage and pit status |
| `circuits.py` | Procedural circuits (`random:<seed>`) calibrated to the bundled four, and `TrackAssets` for any circuit |
| `expert.py` | A map-aware teacher: pure pursuit plus a curvature speed profile. Labels data and gives a reference lap time |
| `render.py` | The CPU camera (`--camera cpu`): the public simulator's renderer with per-point road widths and palettes (`local`, `godot-*`, `random`) fitted to Godot frames; `frame_looks` and `measure` to measure frames |
| `__main__.py` | The `python -m inertia.sim` command line, below |

## Commands

Godot needs installing once: the Linux build the race server runs, or on macOS
the signed macOS app bundle. On Linux it runs under `xvfb-run` when there is no
display (`apt-get install xvfb`). `GODOT_BIN` points at another Godot 4.6.3 binary.

```sh
uv run python -m inertia.sim godot-install
uv run python -m inertia.sim lap --track spielberg                             # one lap, JSON summary
uv run python -m inertia.sim lap --track spa --size 320x240                     # the race's frame size
uv run python -m inertia.sim race --track spielberg --laps 10 --video race.mp4
uv run python -m inertia.sim bench --tracks all,random:0-19 --jobs 8           # one lap per circuit
uv run python -m inertia.sim bench --tracks all,random:0-19 --teacher          # reference laps
uv run python -m inertia.sim preview --track random:7 --out preview.png
uv run python -m inertia.sim record --tracks random:0-49 --camera cpu --palette random --out data/sim/
```

`lap`, `bench` and `race` load a policy as the official runner does
(`--policy`, `--entry-point`, `--weights-dir`; default `driver:Drive`) and print
a JSON summary, including `drive_ms` (p50, p99, max wall-clock per `drive`
call). `lap` exits zero only on a valid lap. `record` saves teacher laps as
`.npz` files with the dataset's field names (`frames`, `speeds`, `actions`,
`curvature_per_m`, `episode_ids`, `ticks`) plus `lateral_m`. Keep them out of git.

Every command uses the Godot camera unless given `--camera cpu`. The CPU camera
renders a frame in about 7 ms against Godot's 35 ms, so it stays for bulk data
and the unit tests; its look is the public renderer's, not the race's.

## Physics and lap rules

`run_lap` uses the public simulator's physics, runoff surfaces, collisions and
track-limit rule. A lap counts once the car has covered the circuit's length, so
it also works from an offset start. Our driver lapped Spielberg in 77.06 s here
and 77.02 s with the public simulator's own lap command (CPU camera). The CPU camera
differs from the public renderer on purpose:

- **Road width.** The public renderer draws every circuit at its mean width; the
  physics uses per-point widths (0.55–1.33 m at Spa, 0.59–1.29 m at Zandvoort). Our
  texture follows the physics, so the camera shows the real track limits.
- **Palettes.** `local` matches the public renderer's colours. `godot-green`,
  `-olive` and `-ochre` are fitted to the dataset's Godot frames
  ([DATA.md](DATA.md#godot-palettes)). `random` samples the measured ranges of
  colours and adds noise, blur, kerbs and runoff for training.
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
  and per-point widths, flat ground, and the pit lane when there is one. Each
  episode's look (colours, sun, noise seed) comes from the camera seed.
- `camera.py` mirrors the private API: `open_camera(centerline_widths, config)`
  with `render(x, y, yaw)`, and `GodotRaceCamera(track, config, colors,
  pit_lane, car_dimensions=...)` with `render(snapshot, idx)`, which draws the
  other cars as small open-wheel models.

`GODOT_BIN` overrides the installed binary, as in the private simulator. On
Linux the Godot tests skip when Godot or `xvfb-run` is missing; CI installs both.

**One look, from the dataset.** We draw what the dataset's Godot frames show,
the organizers' race camera (`*_race_godot`, four-car races) included: road,
edge lines, verge and ground. No kerbs, runoff surfaces, start line or scenery.
We placed those frames on the lap by matching their `curvature_per_m` to the
circuit's (speed × 8 ticks × 0.05 s per frame; correlation 0.94 at Zandvoort,
0.6–0.8 elsewhere) and rendered ours at the same stations:

- No red kerb pixels on any circuit, and no runoff colours.
- Wide cream bands are the 0.055 m edge line seen close up. They don't follow
  the runoff map's kerbs: Silverstone is 90% kerbed in the map and never shows one.
- A flat, untextured light-grey quad with straight edges sometimes covers part
  of the road (1–2% of frames, on straights with no paved runoff in the map). It
  looks like stray pit or paddock geometry; we don't draw it.
- No start line on the road ahead at the start, and no pit lane beside the
  start straight. Ours draws the pit lane only when a race passes one in; its
  geometry is our guess.

The round-1 replay's chase and trackside cameras do show red-and-white kerbs
(about 7× the edge line's width, blocks longer than wide, outside the line),
stands and fences. That is the broadcast view, not the onboard camera the
dataset records.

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

`cv_planner` laps Spielberg in 61.9 s on the Godot camera (320×240), against
77.1 s on the CPU camera: the Godot look is easier for it. With kerbs and runoff
drawn (our earlier `race` style) it failed: 0.74 m/s on average and a cutoff
halfway round. If portal practice shows kerbs on the onboard view after all,
that is our biggest risk.

## Race

`race` runs `driver.py` through a solo race with the race server's mechanics, as
far as the public repos show them. Every control tick the driver gets an
`Observation` with phase `race`, `tyre_wear`, `situation` (`RaceSituation`:
lap, pit window and status, compound, compounds used, grip) and `car_state`
(damage, wear, compound, track-limit strikes), and returns `Action(steering_rad,
target_speed_mps, pit_request, pit_compound)`. Before the start it calls
`choose_starting_tyre(race_info)` if the driver has it. The race ends on our own
lap count; the gym's "done" after two of its own laps is ignored.

- **Tyres** (`tyres.py`): the template's compound specs (soft 1.08 → 0.56 grip,
  wear ×1.55; medium 1.00 → 0.65; hard 0.94 → 0.74, ×0.62; extra drop past a
  cliff). Wear per metre is `tyre_wear_per_m` (0.00022, the template's estimate
  for races of eight laps or more), raised by up to `tyre_wear_lateral_weight`
  under 4 m/s² lateral load. Grip scales the physics friction, multiplied by the
  runoff surface's grip.
- **Pit lane** (`pit.py`): beside the start/finish straight on the driver's
  right, behind a pit wall, from 18 m before the line to 16 m after. A
  `pit_request` queues a stop; the next forward pass of the entry with the
  window open takes the car in. The simulator then drives it at 2 m/s, stops
  it at its box for 2.5 s, fits the requested compound (or a different one)
  and hands back control once it has rejoined. As in the private simulator's
  runoff hook, the car's occupancy map includes the lane only while it is in
  it. A stop costs about 13 s at Spielberg (laps of about 77 s).
- **Damage:** a barrier hit adds `BARRIER_DAMAGE_PCT` × (impact speed / 8 m/s)² + 5%;
  marshals put the car back on the centreline after 3 s. Damage cuts top speed
  by up to half, and full damage retires the car.
- **Rules:** with `mandatory_pit`, a car that finishes without a stop or on one
  compound is disqualified.
- **Guessed, not public:** the pit lane's geometry, speed limit and stop time,
  the damage formula and recovery, and track degradation (1.0 everywhere).
  Opponents, contact and slipstream are a separate feature.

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

`bench` on the CPU camera over the bundled four and `random:0-19` at 160×120 (December 2026):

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
  texture, 127 s in the public renderer (mean width) and 103 s with the first, estimated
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

- Compare the Godot camera with portal practice frames: kerbs there would mean the onboard view changed since the dataset.
- Practice and qualifying scoring (two timed laps, 130 s cutoff).
- Check the pit lane, stop time and damage against portal practice telemetry.
- Train on `record` output from random circuits and palettes, alongside the
  Godot dataset, and evaluate on unseen seeds (a stand-in for hidden circuits).
- DAgger: let our model drive (`run_lap` with a policy and `record=True`); the
  trace's `teacher_steer` and `teacher_speed` label every frame it visits.
- Port `PovCamera.render` to batched PyTorch if rendering becomes the bottleneck
  (see [IDEAS.md](IDEAS.md#render-the-local-simulator-on-the-gpu)).
