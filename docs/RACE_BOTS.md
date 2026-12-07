# Race bots

Scripted opponents for `inertia.racesim`, like the AI of an F1 game: one level that recovers
from mistakes, tries to pass, and avoids the player and each other.

## What's here

- `inertia/racesim/expert.py`: `Skill` and `BOT_SKILL`, `racing_line()` (the racing line as a
  path with heading, curvature and the road beside it), `speed_profile()`, `Traffic` and the
  traffic logic in `Expert._traffic`.
- `inertia/racesim/race.py`: builds each bot from `BOT_SKILL`, passes it the other cars
  as `Traffic` (track gap, lateral offset, speed) every control tick, and `_bot_pit` picks
  the stop from tyre wear and `choose_pit_compound`.

## Driving

Every bot drives the same racing line: the path of least bending inside the white lines (0.36 m
from the car's centre to the edge), so it is wide before a corner, on the inside at the apex and
wide again on the exit. The line is built once per circuit and kept as a smooth path sampled
every 0.1 m.

Speed comes from that path: the cornering grip sets the speed in each bend, then one pass
backwards brakes into it and one pass forwards accelerates out, so a bot never arrives at a
corner too fast and never stops in one. `BOT_SKILL` is 7.0 m/s top speed, 5.5 m/s² cornering
and 5.0 m/s² braking. Off the racing line (passing, or put down away from it after a pit stop)
a bot uses 70% of that grip.

Steering is the lock for the path's curvature a little ahead of the car, plus a correction that
aims the car back at its target at a shallow angle. The correction is capped by speed so a bot
never asks for more than the tyres give.

There is one level. Each car gets its own top speed, cornering and braking (2.5% standard
deviation, clipped to ±7%, seeded per car), a pace factor that changes every lap, a line that
wanders a few centimetres, and a rare small mistake (a lift and a slightly wide line for a
second). `RaceConfig.opponent_noise=False` turns all of it off.

## Traffic

Everything sideways is measured from the racing line, and each other car from the line where
that car is, since the line crosses the road through a corner.

- Follow: brake to keep 0.25 m + 0.25 s behind a car on the bot's current or planned path,
  planning on that car's corner speed rather than its current speed.
- Pass: held up by a slower car, a bot picks a side with room once (the inside of the next
  corner if both are open), moves out, and keeps that side until it is clear. A pass that isn't
  alongside after 6 s is given up for 2.5 s.
- Alongside: a car level with a bot is a hard limit. The bot stays 0.5 m centre to centre on its
  own side, lifts if that leaves it no road, and drops back if squeezed between two cars. It
  slows for these but never below 1 m/s, so a queue can't deadlock.
- Moving across the road is limited to 1.2 m/s and 3 m/s², and to 0.34 m from the edge of the
  road that is still there 1.2 s ahead, so a bot beside the line is back on it before the line
  reaches the edge.
- Defend: with a faster car close behind, a bot drifts 0.3 m to the inside of the next corner.

Cars within 3 m are seen where they are, along and across the road at the bot's station, since
track gaps bend around a hairpin surveyed as a sharp kink; track order still decides who is
ahead, so two bots never wait for each other.

## Recovery

A bot more than 0.4 m from where it aims starts again from where it is and eases back to the
line. Off the road but pointing the right way it rejoins at up to 3 m/s. Pointing more than
1.2 rad away from the line off the road, or 2 rad on it (a spin, not a car turning in to a
hairpin), it turns round at 1.5 m/s and races again once on the road within 0.5 rad.

Contact: as on the server, cars pass through each other without a push or speed change; each
incident is judged for fault and adds a little damage (see [RACESIM.md](RACESIM.md)).

## Status (7 cars, 3 laps with a pit stop each)

One seed each on Spielberg, Monza, Suzuka, Hockenheim, Yas Marina and Sakhir: every car finishes,
no car stops, leaves the road, touches a wall or touches another car. Spa
and Norisring: three wall touches between them, all by a car passing next to the wall. With one
car slowed to 5 m/s on Melbourne and Spielberg the field passes it with one or two contacts per
race. Check: run a race with `on_tick` and print every new entry in `car.contacts` with both
cars' recent state.

## Next

1. A bot passing next to a wall on a narrow road can still brush it (Spa, Norisring).
2. On roads under about 1.4 m wide there is no room to pass a car in the middle of the road.
3. Bots of the same level rarely pass each other; most passing is of a slower car.
