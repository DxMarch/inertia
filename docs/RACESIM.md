# Race simulator

A local race that looks and behaves more like the competition than `gp-sim lap`:

```sh
uv run python -m inertia.racesim --track spa --policy . [--weights-dir <weights folder>] \
    [--laps 3] [--opponents 3] [--grid-slot 3] [--video race.mp4]
# race copies of another driver (ours, an older checkpoint, a teacher) instead of scripted cars
uv run python -m inertia.racesim --track spa --policy . --opponent-policy <dir> \
    [--opponent-entry-point driver:Drive] [--opponent-weights-dir <dir>]
```

`--policy` and `--opponent-policy` can be other checkouts of this repo, e.g. a
`git worktree` of another branch: each driver imports its own `inertia` package.

It prints a JSON summary (position, stops, compounds, whether the race scores, damage,
track-limit strikes, action latency and missed deadlines) and exits zero only when our car
finishes and served a valid pit stop. Code: `inertia/racesim/` (development only, like
`inertia/training/`; race-time code must never import it).

Driving is exactly `gp-sim`'s ([cognition-grand-prix-sim](https://github.com/Zakee47/cognition-grand-prix-sim)):
the same F1TENTH single-track model, RK4 at 0.01 s, 20 Hz control, 8 m/s cap, run-off
surfaces and track-limit test. Everything below is added on top.

| | `gp-sim lap` | `inertia.racesim` |
| --- | --- | --- |
| Camera | CPU renderer, 160×120 | 320×240 server-style view: Godot 4 (`--renderer godot`) or a NumPy approximation |
| Cars | Ours only | Ours plus bots at four difficulties or copies of any driver, drawn in the camera |
| Radar | All slots invalid | 4 nearest cars, with the fields in [DRIVER.md](DRIVER.md) |
| Tyres and pits | None | Wear, grip loss, pit window, mandatory stop and two compounds |
| Race rules | Track limits per lap | 5 strikes (track limits and contacts) = black flag; first step over 50 ms retires the car |
| Racing effects | None | Slipstream, dirty air, contact damage, retired cars left on track (`--keep-retired`) |
| Latency | None | p50, p99, max, steps over 25 ms (target) and over 50 ms (race limit) |

## Camera

Matched to the server's 3D Godot scene (GP1 replay and portal screenshots): dark uniform
tarmac, white edge lines, red and white kerbs, speckled gravel, concrete and asphalt run-off
and barriers from the map's runoff profiles, green grass, hills and a cloudy sky.

- `--renderer godot` renders with Godot 4 itself (`inertia/racesim/godot/`): the circuit is
  built from the public map and drawn by a render server over a local socket. It needs a
  Godot 4 binary (`INERTIA_GODOT`, `godot` on `PATH` or `~/godot/Godot_v4*`) and runs on CPU
  through Mesa's llvmpipe (about 70 ms a frame) or much faster on a GPU; without a display it
  starts under `xvfb-run`.
- The default NumPy renderer approximates the same look in about 25 ms. `Look.dataset()`
  keeps the flatter look of the garage dataset's Godot frames.

## Race rules

As reported by the organizers after GP1:

- **Strikes:** every track-limit excursion (all four wheels past the white line), every new
  car contact and every wall hit is a strike. `--max-strikes` (default 5) black-flags the car.
- **Deadline:** with `--deadline-ms 50`, the first action over the limit retires the car.
  Local timing isn't the race's hardware, so it is off by default; the summary always counts
  steps over 25 ms (`steps_over_warn_ms`) and over 50 ms (`steps_over_50ms`).
- **Retired cars:** cleared from the track by default; `--keep-retired` leaves them parked
  where they stopped as obstacles, as in the GP1 rerun.

## Bots

`--difficulty easy|medium|hard|expert` (default medium) sets every scripted car's skill:

| | Line | Top speed | Corner grip | Noise | Traffic |
| --- | --- | --- | --- | --- | --- |
| easy | centreline | 4.2 m/s | 3 m/s² | high, frequent mistakes | follows |
| medium | halfway to the racing line | 5.0 m/s | 4 m/s² | moderate | follows, passes |
| hard | racing line inside the white lines | 6.0 m/s | 5 m/s² | low | follows, passes, defends |
| expert | racing line using the kerbs (two wheels over) | 7.0 m/s | 6 m/s² | very low | follows, passes, defends |

The racing line is a minimum-curvature line over the track width (an elastic band smoothed
inside the edges, out to the first kerb band for expert). In traffic a bot brakes to keep a
speed-dependent gap to the car ahead, steps out to the side with more room on straights to
pass, leaves a car's width to a car alongside, and drifts to the inside of the next corner
when a faster car is close behind. Each bot pits once when tyre wear and the compound model
say so, inside the pit window. Noise adds steering jitter, a wandering line, lap-to-lap pace
changes and occasional mistakes (a lock-up or running wide); `--no-opponent-noise` turns it
off. With `--opponent-policy` every opponent is a separate instance of that driver, with its
own camera and observations.

## Latency on an H100

Local latency depends on this machine, so the deadline is off by default. To time a
driver on the race's hardware class, race four copies of it on a Modal H100 (uses your
Modal credits; every car's `drive()` runs at the same time on each tick):

```sh
RACESIM_POLICY=<policy dir> RACESIM_WEIGHTS=<weights dir> \
    uv run modal run inertia/racesim/modal_latency.py --track spielberg --seconds 60
```

## Approximations

The organizers' race simulator is private, so these are our guesses, to be checked
against practice telemetry:

- Tyre wear and grip use the compound specs and wear rate from
  `inertia/strategy/tyre_strategy.py`. `--wear-scale` (default 10 ÷ laps) makes a short
  race wear tyres as much as a 10-lap one.
- A pit request is served when the car next crosses the start line inside the pit window.
  The car is parked for `pit_loss_s` (6 s) instead of driving the pit lane.
  `pit_status` is `none`, `requested` or `in_pit`; the real values are unknown.
- Contact between cars adds 5% damage, slows the rear car to 90% of the front car's speed and
  pushes overlapping cars apart; a wall hit adds 20%. The organizers' damage model is unknown.
