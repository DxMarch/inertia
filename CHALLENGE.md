# Cognition Grand Prix: challenge overview

Build an AI driver that sees the track through its car's onboard camera and
drives it. Our driver races every other team's over six Grands Prix, and
points add up to a championship.

Full timetable: https://cognition-grand-prix.vercel.app/#schedule

## Rounds

| Round | Circuit | Notes |
| --- | --- | --- |
| 1 | Austria (Spielberg) | Covered by training data |
| 2 | Britain (Silverstone) | Covered by training data |
| 3 | Belgium (Spa) | Covered by training data |
| 4 | Netherlands (Zandvoort) | Covered by training data (held out in the expanded dataset's split) |
| 5 | Hidden circuit | Not revealed before race day |
| 6 | Hidden circuit | Not revealed before race day |

The driver must **generalise** to unseen circuits, not memorise laps.

- First practice opens at 6pm SF time on the first evening of the hackathon.
- The final round locks at 1pm SF time on Sunday, when hacking ends.
- The final race runs live during the last pitch slot.

## Getting started

1. Create a team on the portal or join one with its code.
2. Start from the [starter template](https://github.com/Zakee47/cognition-grand-prix-contestant-template).
   It has a working starter car, the training data download and a submission check
   (`participants/check_submission.py`).
3. Train the driver and test it in practice.
4. Before each round locks, submit:
   - a public GitHub repo URL with its full 40-character commit SHA, and
   - a Hugging Face model repo URL with its full commit SHA.

   The organizers run exactly those commits, so later pushes don't change the entry.

## Hardware

- Every official run (practice, qualifying, race) gets one NVIDIA H100 80GB.
  Note: the template README says race policies share a single H100.
- The driver must return an action within **50 ms** per step, or the car misses
  that step. Practice and qualifying use 100 ms. The deadline is wall-clock time
  and includes transport.
- Run `check_submission.py` before submitting.

## Each round

1. **Practice** opens 15 minutes before the lock. The car runs alone on its own
   H100, with full telemetry (speed, inputs, tyre wear, damage, pit stops).
2. **Lock:** submissions lock at the round's deadline. One submission per round.
3. **Qualifying:** each car runs alone for a timed lap. Lap times set the grid.
4. **Race:** every car runs together on one shared clock.
5. **Results** and highlights go up on the portal, and the leaderboard updates.

## Race rules

1. Every car must make **at least one pit stop**, or it scores zero.
2. Tyres wear and cars take damage from contact, so strategy matters.
3. Slipstream helps on straights. Dirty air hurts in corners.
4. Going off track gives penalties.

See [SUBMISSION.md](SUBMISSION.md) for the policy contract, tyre and pit fields,
and slipstream details. See [PRACTICE.md](PRACTICE.md) for the practice workflow.
