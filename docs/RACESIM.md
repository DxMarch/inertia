# Race simulator

A local race that looks and behaves more like the competition than `gp-sim lap`:

```sh
uv run python -m inertia.racesim --track spa --policy . [--weights-dir <weights folder>] \
    [--laps 3] [--opponents 3] [--grid-slot 3] [--video race.mp4]
```

It prints a JSON summary (position, stops, compounds, whether the race scores, damage,
track-limit strikes, action latency and missed deadlines) and exits zero only when our car
finishes and served a valid pit stop. Code: `inertia/racesim/` (development only, like
`inertia/training/`; race-time code must never import it).

| | `gp-sim lap` | `inertia.racesim` |
| --- | --- | --- |
| Camera | CPU renderer, 160×120, kerbs, bright grass | 320×240 Godot-style view, matched to the dataset's Godot frames |
| Cars | Ours only | Ours plus map-aware opponents, drawn in the camera |
| Radar | All slots invalid | 4 nearest cars, with the fields in [DRIVER.md](DRIVER.md) |
| Tyres and pits | None | Wear, grip loss, pit window, mandatory stop and two compounds |
| Racing effects | None | Slipstream, dirty air, contact damage |
| Deadline | None | Actions slower than `--deadline-ms` (50) are dropped |

## Camera

Matched by eye to Godot frames from every circuit's `corner` and `race_godot` shards:
blue sky gradient with an occasional sun glow, flat single-colour ground (tan, olive or
green), mottled grey-to-mauve tarmac, thin white edge lines, no kerbs, and coloured
open-wheel cars. Each race samples a random look (`--fixed-look` turns this off), since
the ground and tarmac colours vary by circuit and within a lap. It renders in about 6 ms.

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
- Latency is measured on this machine, not on the race H100.
