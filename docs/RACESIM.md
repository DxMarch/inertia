# Race simulator

A local race that looks and behaves more like the competition than a solo practice lap. Our car
races alone; opponents and everything that needs them (radar, slipstream, dirty air, car
contact, the grid) live on the [race-bots branch](https://github.com/DxMarch/inertia/tree/devin/1796536992-race-bots).

```sh
uv run python -m inertia.racesim --track spa --policy . [--weights-dir <weights folder>] \
    [--laps 3] [--video race.mp4] [--renderer godot]
# solo qualifying before the race, with the race-server deadline enabled
uv run python -m inertia.racesim --track spielberg --policy . --qualifying-laps 1 --deadline-ms 50
```

`--policy` can be another checkout of this repo, e.g. a `git worktree` of another branch:
the driver imports its own `inertia` package.

It prints a JSON summary (stops, compounds, whether the race scores, damage,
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
| Sporting rules | Track limits per lap | Qualifying laps, track-limit time penalty and GP1 black flag |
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
  height and 8° downward pitch (320×240). `--chase-video` films our car with the replay's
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

## Race rules

The [participant tutorial](https://cognition-grand-prix.vercel.app/tutorial#step-format)
says “qualifying breach invalidates lap; 3 race breaches incur a penalty.” The
solo sim applies the GP2 rerun's race rules as follows:

- **Time penalty:** the third track-limit excursion adds one time penalty to the
  finish time used for classification. The tutorial does not specify the sanction
  type or duration, so **5 seconds is a simulator assumption**, not a server rule.
  Change it with `--track-limit-penalty-s` or set a different threshold with
  `--track-limit-penalty-threshold` (0 disables it). Results give both raw
  `race_time_s` and `adjusted_race_time_s`, plus `penalty_s` and individual
  `penalties` with their tick, race time, reason and duration.
- **Black flag:** every track-limit excursion (all four wheels past the white
  line) and every wall hit is a strike. `--max-strikes` (default 5) black-flags the
  car on the combined count. Results also report `track_limit_strikes` and `wall_strikes`
  separately.
- **Deadline:** enable the GP2 50 ms reply limit with `--deadline-ms 50`. Late actions
  are discarded. Up to two isolated misses are allowed; two back-to-back misses
  or a third miss retire the car as `timeout`. Local timing is off by default.
  Results include `late_replies` and `late_reply_events` (tick, race time, measured
  duration and limit); the summary always counts steps over 25 ms
  (`steps_over_warn_ms`) and over 50 ms (`steps_over_50ms`).
- **Stall:** staying below 0.25 m/s for 20 seconds of race time causes a DNF
  (`retired_reason: "stalled"`), not a black flag. Reaching 0.25 m/s or entering a
  server-driven pit phase resets the timer.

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
- A wall hit adds 20% damage, and damage cuts grip by up to 30%. The organizers' damage
  model is unknown.
