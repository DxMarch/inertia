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

| | `gp-sim lap` | `inertia.racesim` |
| --- | --- | --- |
| Camera | CPU renderer, 160×120, kerbs, bright grass | 320×240 Godot-style view, matched to the dataset's Godot frames |
| Cars | Ours only | Ours plus noisy scripted cars or copies of any driver, drawn in the camera |
| Radar | All slots invalid | 4 nearest cars, with the fields in [DRIVER.md](DRIVER.md) |
| Tyres and pits | None | Wear, grip loss, pit window, mandatory stop and two compounds |
| Racing effects | None | Slipstream, dirty air, contact damage |
| Latency | None | p50, p99 and max per action; optional `--deadline-ms` drops slow actions |

## Camera

Matched by eye to Godot frames from every circuit's `corner` and `race_godot` shards:
blue sky gradient with an occasional sun glow, flat single-colour ground (tan, olive or
green), mottled grey-to-mauve tarmac, thin white edge lines, no kerbs, and coloured
open-wheel cars. Each race samples a random look (`--fixed-look` turns this off), since
the ground and tarmac colours vary by circuit and within a lap. It renders in about 6 ms.

## Opponents

Scripted cars follow the centreline at a random lateral offset with their own top speed
(`--opponent-speeds`, default 4.6, 4.8 and 5.0 m/s) and a grip-limited speed profile, and
pit once onto a different compound. Noise makes them imperfect: steering jitter, a slowly
wandering line, ±3% pace from lap to lap and about one mistake every three laps (a lock-up
or running wide). `--no-opponent-noise` turns it off. With `--opponent-policy` every
opponent is a separate instance of that driver, with its own camera and observations.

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
- Opponents follow an offset centreline with a grip-limited speed profile (4.6–5.0 m/s)
  and pit once on medium or hard.
- Contact between cars adds 5% damage and halves the rear car's speed; a wall hit adds 20%.
  The organizers' damage model is unknown.
