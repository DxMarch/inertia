# Ideas for later

Approaches we've considered but parked, with why and when to revisit.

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
- A bridge that renders a frame from the public simulator's car pose
  (`simulation.grand_prix` physics) every control tick.

**Why parked:** about a day of work, and our scene would only approximate theirs.
We already have ~56,000 real Godot frames, including recovery data.

**Revisit if:** the model drives well locally but clearly fails on Godot frames
(offline Zandvoort or portal practice), or the organizers release their Godot
camera for the public circuits.

**Cheaper steps first:**
1. Ask the organizers to add the Godot camera for the public circuits to the
   public simulator.
2. Repaint the local CPU renderer to look more like Godot: `pov.build_texture`
   takes a `palette` (tarmac, grass, kerb and line colours, noise).
3. Train on both renderers with colour, brightness and blur augmentation.

## Render the local simulator on the GPU

**Idea:** port `simulation/grand_prix/pov.py` (a flat textured ground plane under
a sky gradient, about 40 lines) to a batched PyTorch texture lookup, so one GPU
renders thousands of cars at once.

**Why parked:** the CPU renderer takes about 7 ms per 160×120 frame, so many CPU
containers on Modal are enough for data generation and lap tests.

**Revisit if:** we train while driving (reinforcement learning or DAgger) and
rendering becomes the bottleneck.
