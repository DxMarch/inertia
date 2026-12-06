# The challenge

We build an AI driver that drives a simulated race car from its onboard camera.
It races every other team's driver over six Grands Prix, and points add up to a
championship. Timetable: https://cognition-grand-prix.vercel.app/#schedule

## Rounds

| Round | Circuit | Training data |
| --- | --- | --- |
| 1 | Austria (Spielberg) | Yes |
| 2 | Britain (Silverstone) | Yes |
| 3 | Belgium (Spa) | Yes |
| 4 | Netherlands (Zandvoort) | Yes (the dataset's held-out test circuit) |
| 5 | Hidden | No, revealed on race day |
| 6 | Hidden | No, revealed on race day |

The driver must generalise to unseen circuits, not memorise laps. First practice
opens at 6pm SF time on Saturday 5 December; the final round locks at 1pm SF time on Sunday
and its race runs live during the last pitch slot.

## Each round

1. **Practice** opens 15 minutes before the lock. Our car runs alone on the real
   simulator and we get telemetry (speed, inputs, tyre wear, damage, pit stops).
   We can replace the submission until the lock.
2. **Lock:** one submission per round, pinning a GitHub commit and a Hugging Face
   commit (see [SUBMITTING.md](SUBMITTING.md)).
3. **Qualifying:** each car drives one timed lap alone. Lap times set the grid.
4. **Race:** all cars together. Results and the leaderboard go up on the portal.

## Race rules

- **At least one pit stop per race, or the car scores zero.** The race also
  requires two different dry compounds (soft, medium, hard).
- Tyres wear and lose grip; contact causes damage.
- Slipstream helps on straights; dirty air reduces grip in corners.
- Going off track gives penalties.

## Pit stops

- There is a pit window (laps 2–9 in the default 10-lap race). The
  driver sees it in `observation.situation.pit_window_open`.
- The driver requests a stop with `Action(..., pit_request=True, pit_compound="hard")`.
  The stop happens at the next pit entry, and the car leaves on fresh tyres of
  that compound. One or two stops are allowed.
- As far as we can tell, the simulator drives the car through the pit lane: the
  organizers' own race driver keeps its normal steering while requesting a stop.
  Confirm from practice telemetry, and keep requesting until
  `situation.mandatory_stop_served` is true.

## What we have

- **Training data:** the garage dataset (see [TRAINING.md](TRAINING.md)).
- **Testing:** our own simulator, a recreation of the private race server
  (Godot camera, tyres, pit lane, damage; no opponents yet), built on the
  organizers' public one (see the [README](../README.md#simulator)), and portal
  practice as the official check. The organizers' full simulator stays private
  because it contains the hidden tracks.
- **Compute:** no team GPU; each member has Modal credits, and we may train
  locally if we get a good GPU. Official runs get an H100, though the
  baseline driver runs NumPy on CPU (see [DRIVER.md](DRIVER.md)).
