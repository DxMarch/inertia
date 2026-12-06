# Race bots

Scripted opponents for `inertia.racesim`, like the AI of an F1 game: three levels (`easy`,
`medium`, `hard`) that recover from mistakes, try to pass, and avoid the player and each other.

## What's here

- `inertia/racesim/expert.py`: `Skill` and `DIFFICULTIES` (`easy`, `medium`, `hard`),
  `racing_line()` (minimum-curvature elastic band inside the track edges), `Traffic` and the traffic logic in `Expert._traffic`.
- `inertia/racesim/race.py`: builds each bot from `--difficulty`, passes it the other cars
  as `Traffic` (track gap, lateral offset, speed) every control tick, and `_bot_pit` picks
  the stop from tyre wear and `choose_pit_compound`.
- `--difficulty` on `python -m inertia.racesim`.

| | Line | Top speed | Corner grip | Noise | Traffic |
| --- | --- | --- | --- | --- | --- |
| easy | centreline | 4.2 m/s | 3 m/s² | high, frequent mistakes | follows |
| medium | halfway to the racing line | 5.0 m/s | 4 m/s² | moderate | follows, passes |
| hard | racing line inside the white lines | 6.0 m/s | 5 m/s² | low | follows, passes, defends |

Traffic behaviour: brake to keep a speed-dependent gap (0.3 m + 0.35 s) to a car on the
current or planned line, drop below its speed when nearly touching, step out to the side
with more room on straights to pass (hard bots also dive down the inside under braking), never pick a side without room for a car beside it, keep a car's width from a car alongside, and drift to
the inside of the next corner when a faster car is close behind.

Recovery: off the road or pointing more than 0.7 rad away from it (after running wide, a
spin or a wall hit), a bot crawls back towards the centreline at 1.5 m/s, stops to let a
faster car within 3 m behind go by, and races again once back on the road and lined up.

## Status (Spielberg, 4 bots + our CNN, 40–60 s)

- After the "planned line" and "alongside" fixes, hard and medium bots had no contacts
  with each other; before them, two hard bots touched nose-to-tail about 20 times a lap.
- `/tmp/diag.py`-style check: run a race with `on_tick` and print every new
  `contact_strikes` with the nearest car and its distance.

## Next

1. Check the hard racing line never puts four wheels out on all circuits.
2. Start-of-race behaviour: grid launch spacing and turn-1 pile-ups.
3. Yielding when a pass is lost.
4. Clips of bot racing for review (chase view + onboard).
