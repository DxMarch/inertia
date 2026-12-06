# Ideas for later

Approaches we've considered: candidate designs, and parked ideas with why and
when to revisit.

## Approach: learned perception, hand-written driving

An opt-in policy using [learned perception](LEARNED_PERCEPTION.md).
Learn only what is hard to write by hand; keep the rest as short rules we can
tune and fix between rounds.

| Part | Approach | Why |
| --- | --- | --- |
| Steering and road curvature | Learned CNN, imitating the dataset's teachers | 56k labelled Godot images; curvature labels are track geometry, not a teacher's choice |
| Speed, braking, line | Formula from predicted curvature (about √(grip ÷ curvature)), parameters tuned by GA or CMA-ES on local solo laps across circuits | Teachers are deliberately slow; their speed caps differ |
| Pits and tyres | Rules using `race_info`'s compound model (as in `tyre_strategy.py`), calibrated from practice telemetry; always serve the mandatory stop | The local simulator has no tyres or pits |
| Traffic and slipstream | Future work: rules on the 4-car radar | No opponents locally, no radar in the dataset |

**Why not learn everything (e.g. RL from pixels):** too slow for the time we
have, and the only simulator we can train in renders a different camera than
the race. Revisit RL fine-tuning of the speed and line controller once the
baseline works.

## Generate training data with Godot

**Idea:** render training frames with Godot, the competition's camera, instead
of only using the dataset's fixed Godot frames. With Godot in the loop we could
let our own model drive, record where it goes wrong, and label the corrections
(DAgger-style), so training data matches the race camera exactly.

**What it needs:**
- A Godot scene that matches the organizers': track meshes, materials, ground
  and sky colours, lighting, and the camera (100° FOV, 0.20 m height, 8° pitch,
  320×240). Their Godot setup is in the private simulator, so we'd rebuild it.
- Godot 4 plus a virtual display (`xvfb`) or GPU rendering on Modal.
- A bridge that renders a frame from the simulator's car pose
  (`simulation.grand_prix` physics) every control tick.

**Why parked:** about a day of work, and our scene would only approximate theirs.
We already have ~56,000 real Godot frames, including recovery data.

**Revisit if:** the model drives well locally but clearly fails on Godot frames
(offline Zandvoort or portal practice), or the organizers release their Godot
camera for the public circuits.

**Cheaper steps first:**
1. Ask the organizers to add the Godot camera for the public circuits to the
   practice simulator.
2. Repaint the local CPU renderer to look more like Godot: `pov.build_texture`
   takes a `palette` (tarmac, grass, kerb and line colours, noise).
3. Train on both renderers with colour, brightness and blur augmentation.

## Our own simulator

**Idea:** build our own simulator instead of relying on the organizers' public
one: pits, tyre wear and opponents for strategy tuning, a Godot-like camera, and
randomised tracks to practise for the hidden circuits.

**Why parked:** the practice simulator covers solo laps, and a baseline driver
comes first.

**Revisit if:** strategy or traffic rules need testing we can't do locally, or
the practice simulator stays far from the race. It would combine with
Godot-rendered training data above.

## Render the local simulator on the GPU

**Idea:** port `simulation/grand_prix/pov.py` (a flat textured ground plane under
a sky gradient, about 40 lines) to a batched PyTorch texture lookup, so one GPU
renders thousands of cars at once.

**Why parked:** the CPU renderer takes about 7 ms per 160×120 frame, so many CPU
containers on Modal are enough for data generation and lap tests.

**Revisit if:** we train while driving (reinforcement learning or DAgger) and
rendering becomes the bottleneck.

## Kerbs and run-off in the onboard view

**Idea:** draw the map's red and white kerbs, gravel and asphalt run-off in the Godot
onboard view, as the GP1 replay and portal screenshots show
(`KERBS_AND_RUNOFF` in `inertia/racesim/godot_camera.py`).

**Why parked:** the dataset's onboard frames show only a thin light edge band with grass
right behind it, so the onboard view matches that.

**Revisit if:** race frames show kerbs or run-off, or a driver trained on the dataset look
struggles with them in the race.
