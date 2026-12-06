# Race simulator

A local race that looks and behaves more like the competition than a solo practice lap:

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

Driving is exactly that of `inertia/racesim/base/`, our copy of the organizers' public practice simulator ([cognition-grand-prix-sim](https://github.com/Zakee47/cognition-grand-prix-sim) at `e91c1b4`):
the same F1TENTH single-track model, RK4 at 0.01 s, 20 Hz control, 8 m/s cap, run-off
surfaces and track-limit test. Everything below is added on top.

| | Solo lap (`inertia.racesim.base lap`) | `inertia.racesim` |
| --- | --- | --- |
| Camera | CPU renderer, 160×120 | 320×240 server-style view: Godot 4 (`--renderer godot`) or a NumPy approximation |
| Cars | Ours only | Ours plus noisy scripted cars or copies of any driver, drawn in the camera |
| Radar | All slots invalid | 4 nearest cars, with the fields in [DRIVER.md](DRIVER.md) |
| Tyres and pits | None | Wear, grip loss, pit window, mandatory stop and two compounds |
| Race rules | Track limits per lap | 5 strikes (track limits and contacts) = black flag; first step over 50 ms retires the car |
| Racing effects | None | Slipstream, dirty air, contact damage, retired cars left on track (`--keep-retired`) |
| Latency | None | p50, p99, max, steps over 25 ms (target) and over 50 ms (race limit) |

## Camera

Matched to the server's 3D Godot scene (GP1 replay and portal screenshots), road and kerbs
only: dark uniform tarmac, white edge lines, red and white kerbs, speckled gravel, concrete
and asphalt run-off from the map's runoff profiles, the pit lane, green grass, hills and a
cloudy sky. No buildings, grandstands or barrier walls are drawn.

- `--renderer godot` renders with Godot 4 itself (`inertia/racesim/godot/`): the circuit is
  built from the public map and drawn by a render server over a local socket. Team liveries
  are drawn on procedural open-wheel cars, scaled to the race's 0.58 m × 0.31 m car footprint.
  The four GP1 replay liveries are deep teal/lime (01, car 20), red/white (02, car 33),
  orange/copper (03, car 47) and blue/gold (04, car 19). Local grids cycle through these
  liveries. This renderer needs a
  Godot 4 binary (`INERTIA_GODOT`, `godot` on `PATH` or `~/godot/Godot_v4*`; the organizers
  pin 4.6.3-stable) and runs on CPU
  through Mesa's llvmpipe (about 70 ms a frame) or much faster on a GPU; without a display it
  starts under `xvfb-run`.
- The default NumPy renderer approximates the same look in about 25 ms. `Look.dataset()`
  keeps the flatter look of the garage dataset's Godot frames.

## Race rules

As reported by the organizers after GP1:

- **Strikes:** every track-limit excursion (all four wheels past the white line), every new
  car contact (touching the same car again within 1 s is the same incident) and every wall hit is a strike. `--max-strikes` (default 5) black-flags the car.
- **Deadline:** with `--deadline-ms 50`, the first action over the limit retires the car.
  Local timing isn't the race's hardware, so it is off by default; the summary always counts
  steps over 25 ms (`steps_over_warn_ms`) and over 50 ms (`steps_over_50ms`).
- **Retired cars:** cleared from the track by default; `--keep-retired` leaves them parked
  where they stopped as obstacles, as in the GP1 rerun.

## Opponents

Scripted cars follow the centreline at a random lateral offset with their own top speed
(`--opponent-speeds`, default 4.6, 4.8 and 5.0 m/s) and a grip-limited speed profile, and
pit once near their compound's wear cliff, onto a compound from the tyre model. Noise makes
them imperfect: steering jitter, a slowly wandering line, ±3% pace from lap to lap and about
one mistake every three laps (a lock-up or running wide); `--no-opponent-noise` turns it off.
They brake to keep 0.35 s (plus 0.25 m) behind a car directly ahead, and never pass.
With `--opponent-policy` every opponent is a separate instance of that driver, with its own
camera and observations. Smarter bots (difficulty levels, racing lines, passing) are parked on
the `devin/1796536992-race-bots` branch.

## Approximations

The organizers' race simulator is private, so these are our guesses, to be checked
against practice telemetry:

- Tyre wear and grip use the compound specs and wear rate from
  `inertia/strategy/tyre_strategy.py`. `--wear-scale` (default 10 ÷ laps) makes a short
  race wear tyres as much as a 10-lap one.
- Inside the pit window, a pending request takes the car into the pit lane at its entry
  (one or two stops). The lane runs along the pit building from the portal's venue data
  (`inertia/racesim/data/venues.json`, from the portal's circuit sources) with 6 m entry and
  exit ramps, on the building's side of the start straight. The car drives it at 2 m/s,
  stops 2.5 s in the box halfway along, and rejoins on the requested compound: about 15 s
  lost at Spielberg. The real pit-lane speed, dwell and geometry are unknown.
  `pit_status` is `none`, `requested` or `in_pit`; the real values are unknown.
- Opponents follow an offset centreline with a grip-limited speed profile (4.6–5.0 m/s).
- Contact between cars adds 5% damage, slows the rear car to 90% of the front car's speed and
  pushes overlapping cars apart; a wall hit adds 20%. The organizers' damage model is unknown.
