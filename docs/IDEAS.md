# Ideas for later

Approaches we've considered: candidate designs, and parked ideas with why and
when to revisit.

## Approach: learned perception, hand-written driving

One possible design (not built yet). Learn only what is hard to write by hand;
keep the rest as short rules we can tune and fix between rounds.

| Part | Approach | Why |
| --- | --- | --- |
| Steering and road curvature | Learned CNN, imitating the dataset's teachers | 56k labelled Godot images; curvature labels are track geometry, not a teacher's choice |
| Speed, braking, line | Formula from predicted curvature (about √(grip ÷ curvature)), parameters tuned by GA or CMA-ES on laps in our simulator across circuits | Teachers are deliberately slow; their speed caps differ |
| Pits and tyres | Rules using `race_info`'s compound model (as in `tyre_strategy.py`), calibrated from practice telemetry; always serve the mandatory stop | Our simulator's tyres and pits are guesses until checked against practice |
| Traffic and slipstream | Rules on the 4-car radar | No opponents locally, no radar in the dataset |

**Why not learn everything (e.g. RL from pixels):** too slow for the time we
have, and the only simulator we can train in renders a different camera than
the race. Revisit RL fine-tuning of the speed and line controller once the
baseline works.

## Generate training data with Godot

**Started:** `inertia/sim/godot/` renders the race server's camera with Godot
4.6.3, calibrated on the dataset's frames ([SIMULATOR.md](SIMULATOR.md#godot-camera)).
`record` and `run_lap` take `--camera godot`, so DAgger-style data with our own
model driving is possible on the Godot view.

**Still open:** check the `race` style against portal practice, and train on
both renderers with colour, brightness and blur augmentation.

## Our own simulator

**Idea:** build our own simulator instead of relying on the organizers' public
one: pits, tyre wear and opponents for strategy tuning, a Godot-like camera, and
randomised tracks to practise for the hidden circuits.

**Started:** `inertia/sim/` adds randomised tracks, palettes and a map-aware
teacher on the public simulator's physics ([SIMULATOR.md](SIMULATOR.md)), the
race server's Godot camera, and a solo race with tyres, a pit lane and damage.
Opponents, contact and slipstream are a separate feature.

**Why the rest is parked:** the public simulator covers solo laps, and a baseline driver
comes first.

**Revisit if:** strategy or traffic rules need testing we can't do locally, or
the public simulator stays far from the race. It would combine with
Godot-rendered training data above.

## Render the local simulator on the GPU

**Idea:** port `simulation/grand_prix/pov.py` (a flat textured ground plane under
a sky gradient, about 40 lines) to a batched PyTorch texture lookup, so one GPU
renders thousands of cars at once.

**Why parked:** the CPU renderer takes about 7 ms per 160×120 frame, so many CPU
containers on Modal are enough for data generation and lap tests.

**Revisit if:** we train while driving (reinforcement learning or DAgger) and
rendering becomes the bottleneck.
