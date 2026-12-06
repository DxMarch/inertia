# Race simulator

A local race that looks and behaves more like the competition than a solo practice lap:

```sh
uv run python -m inertia.racesim --track spa --policy . [--weights-dir <weights folder>] \
    [--laps 3] [--opponents 6] [--grid-slot 3] [--video race.mp4]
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

Driving is exactly that of the organizers' public practice simulator, imported from its package ([cognition-grand-prix-sim](https://github.com/Zakee47/cognition-grand-prix-sim) at `e91c1b4`):
the same F1TENTH single-track model, RK4 at 0.01 s, 20 Hz control, 8 m/s cap, run-off
surfaces and track-limit test. Everything below is added on top.

## Circuits

`--track` takes the organizers' four bundled circuits plus any added under
`inertia/racesim/data/circuits/`. That folder holds the other 21 circuits of the
[TUM racetrack database](https://github.com/TUMFTM/racetrack-database/tree/e59595d1f3573b30d1ded6a08984935b957688e0)
(LGPL-3.0, see `LGPL-3.0.txt` there): Austin, BrandsHatch, Budapest, Catalunya, Hockenheim, IMS,
Melbourne, MexicoCity, Montreal, Monza, MoscowRaceway, Norisring, Nuerburgring, Oschersleben,
Sakhir, SaoPaulo, Sepang, Shanghai, Sochi, Suzuka and YasMarina. List them with
`uv run python -m inertia.racesim.circuits list`; `--track` is case-insensitive. Add one from a TUM-format survey
(`x_m,y_m,w_tr_right_m,w_tr_left_m` at real scale, e.g. from the
[TUM racetrack database](https://github.com/TUMFTM/racetrack-database)):

```sh
uv run python -m inertia.racesim.circuits add path/to/Monza.csv
```

It scales the survey like the organizers' own map build (positions × 0.08, widths × 0.155) and
writes the map, centreline and a default run-off file (2 m asphalt, 10 m grass, armco) to edit.

| | Solo lap (`gp-sim lap`) | `inertia.racesim` |
| --- | --- | --- |
| Camera | CPU renderer, 160×120 | 320×240 server-style view: Godot 4 (`--renderer godot`) or a NumPy approximation |
| Cars | Ours only | Ours only (radar slots invalid, position 1) |
| Tyres and pits | None | Wear, grip loss, pit window, mandatory stop and two compounds |
| Sporting rules | Track limits per lap | Qualifying laps and GP2 race penalties, black flags and retirements |
| Damage | None | Wall hits add damage, which costs grip |
| Latency | None | p50, p99, max, steps over 25 ms (target) and over 50 ms (race limit) |

## Camera

The Godot onboard view matches the dataset's onboard frames: mottled mauve-grey road, a thin
light edge band (about 4.7 cm, about (182, 161, 160) on screen), grass right behind it, a lilac pit lane and a
plain blue sky. The map's kerbs and run-off are not drawn (`KERBS_AND_RUNOFF`; see
docs/IDEAS.md). No buildings, grandstands or barrier walls are drawn.

- `--renderer godot` renders with Godot 4 itself (`inertia/racesim/godot/`): the circuit is
  built from the public map and drawn by a render server over a local socket. Team liveries
  are drawn on procedural open-wheel cars (for chase views of our car), scaled to the race's 0.58 m × 0.31 m car footprint.
  The four GP1 replay liveries are deep teal/lime (01, car 20), red/white (02, car 33),
  orange/copper (03, car 47) and blue/gold (04, car 19). This renderer needs a
  Godot 4 binary (`GODOT_BIN` as the private simulator reads it, `INERTIA_GODOT`, `godot` on `PATH` or `~/godot/Godot_v4*`; the organizers
  pin 4.6.3-stable) and runs on CPU
  through Mesa's llvmpipe (about 70 ms a frame) or much faster on a GPU; without a display it
  starts under `xvfb-run`.
- Cameras: the onboard camera the policy sees keeps the template's 100° horizontal FOV, 0.20 m
  height and 8° downward pitch (320×240). The solo simulator's `--chase-video` (not on this branch) films our car with the replay's
  broadcast chase cam, fitted to the GP1 replay on the Spielberg main straight from the road
  edges' vanishing point and the car's wheel rows and width: about 97° horizontal FOV at
  16:9, 0.32 m up, 13° down and 0.87 m behind the car. Its heading lags the car's through
  corners. In the replay it also closes to about 0.7 m when the car brakes, which isn't
  modelled.
- The default NumPy renderer approximates the same look in about 25 ms. `Look.dataset()`
  keeps the flatter look of the garage dataset's Godot frames.

## Qualifying

Set `--qualifying-laps N` to run N solo timed laps before the race, starting on the
centreline at the timing line, with a fresh instance of the driver. The driver sees the
qualifying phase and no open pit window. The race's track-limit test applies: a lap with any
breach is invalid, including when an excursion carries across the line onto the next lap. An
invalid lap does not prevent later valid laps.

Qualifying checks a **100 ms** wall-clock deadline for each driver call, following the
qualifying budget in [DRIVER.md](DRIVER.md); a late reply ends the session locally.
`--qualifying-deadline-ms 0` disables the check. The JSON `qualifying` object shows the laps,
their validity and the best valid time. With one car there is no grid to set, and this is a
single session, not the portal's Q1/Q2/Q3 format.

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
sim applies the GP2 rerun's race rules as follows:

- **Time penalty:** the third track-limit excursion adds one time penalty to the
  finish time used for classification. The tutorial does not specify the sanction
  type or duration, so **5 seconds is a simulator assumption**, not a server rule.
  Change it with `--track-limit-penalty-s` or set a different threshold with
  `--track-limit-penalty-threshold` (0 disables it). Results give both raw
  `race_time_s` and `adjusted_race_time_s`, plus `penalty_s`.
- **Black flag:** five combined track-limit and wall strikes (`--max-strikes`, default 5)
  or three at-fault car contacts disqualify the car. Results report the three counts separately.
- **Contact penalty:** only the car at fault receives 5 s (`--contact-penalty-s`), and the lap
  still counts. No penalty applies in the first 5 s of lap 1, when either car is below 0.25 m/s,
  or when the pair has already been penalized within 5 s. The sim assigns fault to the car
  moving more toward the other along the impact direction; when nearly tied it uses the
  trailing car, and a symmetric incident has no fault.
- **Deadline:** late actions are discarded. With `--deadline-ms 50`, up to two isolated
  misses are allowed; two back-to-back misses or a third miss retire the car as `timeout`.
  Local enforcement is off by default. Timing stats still count steps over 25 ms and 50 ms.
- **Retirement:** below 0.25 m/s for 20 continuous seconds after lights-out causes a
  `stalled` DNF, not a black flag. Reaching the speed threshold or entering a server-driven
  pit phase resets the timer. Retired cars are removed from traffic and all driver cameras
  even if the legacy `--keep-retired` flag is passed. Broadcast callbacks still receive them.
- **Results:** the JSON summary contains each car's `contacts`, `penalties`,
  `late_reply_events` and `retired_reason`. Event timestamps use the race clock; lights-out
  is tick zero. The ego car's details also appear at the top level.

## Opponents

Scripted cars follow the centreline at a random lateral offset with their own top speed
(`--opponent-speeds`, default 4.6, 4.8 and 5.0 m/s) and a grip-limited speed profile, and
pit once near their compound's wear cliff, onto a compound from the tyre model. Noise makes
them imperfect: steering jitter, a slowly wandering line, ±3% pace from lap to lap and about
one mistake every three laps (a lock-up or running wide); `--no-opponent-noise` turns it off.
They brake to keep 0.35 s (plus 0.25 m) behind a car directly ahead, and never pass.
With `--opponent-policy` every opponent is a separate instance of that driver, with its own
camera and observations. `--difficulty` sets the bots' skill (docs/RACE_BOTS.md).

## Approximations

The organizers' race simulator is private, so these are our guesses, to be checked
against practice telemetry:

- Tyre grip uses the compound specs from `inertia/strategy/tyre_strategy.py` (unverified).
  Wear per metre is the template's base rate (0.0005 under 8 laps, else 0.00022) × the
  compound's wear rate × track degradation × a lateral-load factor of 1.337 + 0.238·min(1, κv²/4).
  The factor and the short-race rate are fitted to the dataset's `race_traffic_tyrewear`
  shards (R² 0.85, compound ratio soft/medium 1.55); the long-race rate is not checked.
  `--wear-scale` (default 1) multiplies it.
- Pit stops copy real stops in the server's GP1 practice telemetry at Silverstone and Spa
  (`inertia/racesim/pit.py`). A request stays pending, with `pit_status` still `not_required`,
  until the car passes the approach station inside the pit window (Silverstone 84 m and Spa
  122 m, measured; Spielberg 107.5 m and Zandvoort 69.5 m, 12.5 m before where the dataset's
  limiter starts, as at the measured two). Other circuits follow the measured stops' pattern, an
  assumption: the lane ends 4.5 m before the end of the first straight of at least 40 m after the
  first 15% of the lap (30% of the lap if there is none). Then:

  | `pit_status` | Who drives | Distance | Time |
  |---|---|---|---|
  | `approach` | Driver steers, speed capped at 2.17 m/s | 28 m | about 13 s |
  | `entering` | Server, into the lane 2.77 m off the centreline | 15.9 m | 4.4 s |
  | `serving` | Stopped; fresh tyres at the end | – | 2.0 s |
  | `exiting` | Server, along the lane | 8.8 m | 2.65 s |
  | `merging` | Server, back to the centreline | 11.2 m | 2.8 s |
  | `complete` | Driver again, leaving at 4.5 m/s | | |

  The policy keeps getting observations throughout, and from `entering` to `merging` its
  actions are ignored. The lane is on the right, as at Silverstone and Spa, along the end of a
  straight, and is drawn in lilac. A lane that would end in a bend too tight to run inside starts
  earlier (only possible at unmeasured circuits).
- Contact between cars is an impact between equal-mass bodies: overlapping cars are pushed
  apart, the closing speed is exchanged with a restitution of 0.2 (sideways motion is
  scrubbed), and each impact faster than 0.5 m/s (not a car leaning on another) adds 4% damage
  per m/s of closing speed to both cars, so a 5 m/s hit matches a wall hit's 20%. The
  organizers' damage model is unknown.
- A wall hit adds 20% damage, and damage cuts grip by up to 30%. The organizers' damage
  model is unknown.
