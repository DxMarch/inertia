# Race bots

Scripted opponents for `inertia.racesim`, like the AI of an F1 game: one level that recovers
from mistakes, tries to pass, and avoids the player and each other.

## What's here

- `inertia/racesim/expert.py`: `Skill` and `BOT_SKILL`, `racing_line()` (minimum-curvature
  line inside the track edges), `Traffic` and the traffic logic in `Expert._traffic`.
- `inertia/racesim/race.py`: builds each bot from `BOT_SKILL`, passes it the other cars
  as `Traffic` (track gap, lateral offset, speed) every control tick, and `_bot_pit` picks
  the stop from tyre wear and `choose_pit_compound`.

The bots drive a minimum-curvature racing line inside the white lines: wide before a corner,
the apex in the middle, wide again on the exit. Top speed is 6.0 m/s, corner grip 5 m/s²,
braking 6 m/s². Each bot's top speed, grip and braking get their own spread (4% standard
deviation, clipped to ±10%, seeded per car), plus a little noise in steering, speed and line, so
the field spreads out instead of driving identically.

Traffic behaviour: brake to keep a speed-dependent gap (0.3 m + 0.35 s) to a car on the
current or planned line, planning on its corner speed rather than its current speed, and stop
behind it when within that gap. Bots pick a passing side once, with room for a
car beside the one they pass (down the inside under braking), and keep it until
they are clear. A car level with a bot, or with its nose up to the bot's rear wheels, is a hard
limit: the bot stays on its own side of it, 0.55 m centre to centre (a car's width plus room for
yaw), even if that keeps it wide off the road, and drops back if squeezed between two cars. Bots
move across the road at no more than 1.6 m/s for traffic, so they never swerve. Bots drift to the
inside of the next corner when a faster car is close behind. Cars within 3 m are seen where they
are, in the bot's own frame, since track gaps bend around a hairpin surveyed as a sharp kink;
track order still decides who is ahead, so two bots never wait for each other.

Recovery: a bot pointing more than 1.2 rad away from the road (a spin or a wall hit) crawls back
at 1.5 m/s, stops to let a faster car within 3 m behind go by, and races again once back on the
road within 0.5 rad. The road direction is checked over several chords (1 m either side, 3 m
ahead, 3 m either side), so a car mid-turn in a hairpin surveyed as a kink (Spielberg turn 1)
doesn't look spun. A bot off the road but pointing the right way rejoins at up to 3 m/s.

Contact: as on the server, cars pass through each other without a push or speed change; each
incident is judged for fault and adds a little damage (see [RACESIM.md](RACESIM.md)).

## Status (7 cars, 2 laps)

One seed each on Budapest, Catalunya, Silverstone, Spa and Zandvoort plus three Spielberg seeds:
0 to 2 contacts per race, mostly in Spielberg's turn 1 on lap 1. Check: run a race with
`on_tick` and print every new entry in `car.contacts` with both cars' recent state.

## Next

1. Check the racing line never puts four wheels out on all circuits.
2. Fewer touches in tight first-lap hairpins.
