# Race simulator

A local race that looks and behaves more like the competition than a solo practice lap:

```sh
uv run python -m inertia.racesim --track spa --policy . [--weights-dir <weights folder>] \
    [--laps 3] [--opponents 3] [--grid-slot 3] [--video race.mp4]
# race copies of another driver (ours, an older checkpoint, a teacher) instead of scripted cars
uv run python -m inertia.racesim --track spa --policy . --opponent-policy <dir> \
    [--opponent-entry-point driver:Drive] [--opponent-weights-dir <dir>]
# solo qualifying before the race, with the race-server deadline enabled
uv run python -m inertia.racesim --track spielberg --policy . --qualifying-laps 1 --deadline-ms 50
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
| Sporting rules | Track limits per lap | Solo qualifying grid, track-limit time penalty and GP1 black flag |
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

## Qualifying

Set `--qualifying-laps N` to send each entrant out alone for N timed laps, starting
on the centreline at the timing line. By default qualifying is off and `--grid-slot`
sets our start position, as before. Each driver sees the qualifying phase, no
opponents and no open pit window. The same track-limit test as in the race applies:
a lap with any breach is invalid, including when an excursion carries across the
line onto the next lap. An invalid lap does not prevent later valid laps.

Qualifying checks a **100 ms** wall-clock deadline for each in-process driver call,
following the qualifying budget in [DRIVER.md](DRIVER.md); a late reply ends that
car's session locally. `--qualifying-deadline-ms 0` disables the local check.
Entrants grid fastest best valid lap first, then cars with no valid time, using
manual grid order to break ties. The JSON `qualifying` array shows each entrant's
laps, validity, best time and grid position. This is a single qualifying session,
not the portal's full Q1/Q2/Q3 elimination format.

## Standing start

The grid has two columns, pole on the left, with 1.6 m between rows, a 0.1 m
stagger within each row, and each column 0.4 m off centre. Pole starts 0.75 m
behind the line. These dimensions are estimates from the GP1 replay's opening
aerial shot.

Five red lights come on one per second, then all go out together after a seeded
0.5–1.5 s hold. The race clock starts at lights out; policies receive normal
observations on the grid, but their actions cannot move the cars until lights
out. `--video` shows the lights over the onboard footage without drawing them
into policy observations. Scripted cars get separate seeded reaction delays
of 0.15–0.35 s (at 20 Hz); policy cars get no added delay. The replay starts at
launch, so the countdown, release timing, and pre-start policy calls are local
approximations, not measured server behavior.

## Race rules

The [participant tutorial](https://cognition-grand-prix.vercel.app/tutorial#step-format)
says “qualifying breach invalidates lap; 3 race breaches incur a penalty.” The
organizers' GP1 rerun report separately described a black flag after five strikes
for track limits or collisions, including contact with a retired car. The sim
treats these as distinct sanctions:

- **Time penalty:** the third track-limit excursion adds one time penalty to the
  finish time used for classification. The tutorial does not specify the sanction
  type or duration, so **5 seconds is a simulator assumption**, not a server rule.
  Change it with `--track-limit-penalty-s` or set a different threshold with
  `--track-limit-penalty-threshold` (0 disables it). Results give both raw
  `race_time_s` and `adjusted_race_time_s`, plus `penalty_s`.
- **Black flag:** every track-limit excursion (all four wheels past the white
  line), every new car contact and every wall hit is a strike. Touching the same
  car again within 1 s is the same incident. `--max-strikes` (default 5)
  black-flags the car, regardless of any time penalty.
- **Deadline:** with `--deadline-ms 50`, the first action over the limit retires the car.
  Local timing isn't the race's hardware, so it is off by default; the summary always counts
  steps over 25 ms (`steps_over_warn_ms`) and over 50 ms (`steps_over_50ms`).
- **Retired cars:** cleared from the track by default; `--keep-retired` leaves them parked
  where they stopped as static obstacles, as in the GP1 rerun. Hitting one counts as a strike
  for the active car.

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
- Contact between cars is an impact between equal-mass bodies: overlapping cars are pushed
  apart, the closing speed is exchanged with a restitution of 0.2 (sideways motion is
  scrubbed), and each impact faster than 0.5 m/s (not a car leaning on another) adds 4% damage
  per m/s of closing speed to both cars, so a 5 m/s hit matches a wall hit's 20%. A retired car
  left on track is a static obstacle: it never moves, and the car hitting it takes the whole
  impact. The organizers' damage model is unknown.
