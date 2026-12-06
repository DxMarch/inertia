# Learned perception, formula-based speed

The policy learns teacher steering in radians and unsigned road curvature in
1/m from the [garage dataset](TRAINING.md), including both renderers. It uses
a single 160×120 RGB frame, crops the sky inside the model, and augments
training frames with colour jitter and horizontal flips. The model never
learns the teachers' speed targets. Zandvoort stays out of CNN training and the
original speed-parameter search.

## Train

```sh
# Modal L4; omit --run-id to generate a fresh ID, or choose an unused ID
uv run modal run --detach -m inertia.training.modal_learned_perception \
  --epochs 18

# Retrieve the checkpoint used for the results below
mkdir -p weights/learned-perception
uv run modal volume get inertia-runs /learned-perception-v2/learned-perception.pt \
  weights/learned-perception/learned-perception.pt

# Alternatively, train the same network on a local GPU
uv run --group train python -m inertia.training.learned_perception \
  --dataset data/gp-dataset --output weights/learned-perception
```

The local entry point is `inertia.learned_driver:Driver`. It requires the
exported TorchScript checkpoint and runs inference on the CPU. For official
submissions, see [policy selection](DRIVER.md#select-a-policy).
Its speed limit scales as the square root of
grip over curvature, also accounting for the requested steering angle.
It reduces commanded speed further when entering a bend too fast. If the
camera's near-road center is substantially offset and agrees with the direction
of the center farther ahead, the driver blends in a stronger inward correction
and caps speed during recovery. It computes the grip-based speed limit from
the steering angle it will actually send. Otherwise it leaves the CNN's
steering and formula-based speed alone. The stock tyre and mandatory-stop logic
is unchanged.

## Evaluate

```sh
# Tune on the training circuits with the same solo-lap engine as gp-sim lap
uv run --group train python -m inertia.training.tune_learned_speed \
  --weights-dir weights/learned-perception --tracks Spielberg Silverstone Spa --workers 3

# Evaluate the policy, separately from the speed search
uv run --group train gp-sim lap --track Zandvoort --policy . \
  --entry-point inertia.learned_driver:Driver --weights-dir weights/learned-perception
```

With the [model factory](https://github.com/DxMarch/inertia/pull/14) present, the
same trainer and driver can be ranked alongside other approaches:

```sh
uv run python -m inertia.training --backend modal \
  --plugin inertia.training.learned_plugin train learned-perception --gpu L4 --seed 42
uv run python -m inertia.training --backend modal \
  --plugin inertia.training.learned_plugin benchmark
```

Pass the other approaches' plug-ins to the benchmark as well when their
artifacts are in the registry. Replay scores compare against the teachers'
speed labels; use solo laps to judge the independently tuned speed formula.

## Results

The [Modal run](https://modal.com/apps/danielm1237/main/ap-1nKAt0TFZAsjXLhGXw4srw)
trained on 53,270 frames and reached 0.04222 rad steering MAE and 0.04362 1/m
curvature MAE on 14,573 held-out frames. A seed-0 genetic search evaluated 14
speed configurations on Spielberg, Silverstone and Spa. The defaults use
the fastest configuration that completed all three cleanly.

| Original local solo lap (seed 0, before recovery guard) | Stock driver | Learned policy |
| --- | ---: | ---: |
| Spielberg | 77.02 s | 54.21 s |
| Silverstone | 105.46 s | 76.90 s |
| Spa | 126.98 s | 90.42 s |
| Zandvoort (held out) | 78.90 s | 60.09 s |

Both policies completed all four laps with zero excursions. In the local
model factory benchmark using the Modal registry artifacts,
`learned-perception/20261206-0938-learned-v2` ranked first of four in solo
laps (4/4 valid, 281.62 s total) and fourth in teacher replay (score
0.132736, steering MAE 0.04223 rad, target-speed MAE 1.702 m/s). The
controller is tuned for lap time, not teacher speed agreement.
Local CPU startup was 1.58 s and driving latency was 2.91 ms at p99 across
362 Godot race frames with synthetic radar and race state. Neither check
includes official worker transport or live portal practice.

The original policy collided on Spa in the Modal factory run. With the same
weights, seed 0 and a 130 s solo cutoff, learned perception with the recovery
guard completed all four circuits and all eight laps in continuous two-lap
stints, with no collisions or excursions:

| Circuit | Modal solo before | Modal solo with recovery | Modal two-lap stint with recovery |
| --- | ---: | ---: | ---: |
| Spielberg | 54.10 s | 55.86 s | 55.86 / 56.91 s |
| Silverstone | 77.13 s | 79.14 s | 79.14 / 80.00 s |
| Spa | Collision at 55.22 s | 91.78 s | 91.78 / 91.20 s |
| Zandvoort | 60.05 s | 59.90 s | 59.90 / 60.18 s |

The solo tests and continuous stints do not simulate opponents, tyre wear,
pit stops, or official worker transport.

## Lap-memory policy

`inertia.lap_memory_driver:Driver` uses the same checkpoint, steering and pit
strategy. It drives lap one with the original speed controller and records
curvature against integrated speed at 20 Hz. From lap two, a rolling preview
can raise the speed cap on clear straights and set a braking limit before
corners. Each lap transition resets the distance estimate; a distinctive
recent curvature match can correct local drift. Ambiguous matches do not
reset confidence, and the driver falls back to live speed when confidence
expires or the car is pitting or recovering.

`lap-memory` is opt-in for official submissions. Register it with the model factory using
`--plugin inertia.training.lap_memory_plugin`. The factory's one-lap
benchmark cannot distinguish it from learned perception with the same
weights. To compare lap two, run continuous two-lap stints with both policies
and the same checkpoint:

```sh
uv run --group train python -m inertia.training.compare_lap_memory \
  --weights-dir weights/learned-perception --workers 4
```

Each JSON row reports both lap times, track-limit excursions and contacts
(a solo wall collision ends the run). A null time means the lap did not finish.
This test supplies a lap counter but no opponents, tyre wear or pit stops.

Before the recovery guard, with the checkpoint above and seed 0, both policies
matched on lap one and completed it cleanly on all four circuits. Lap two:

| Circuit | Learned | Lap memory | Excursions (learned / memory) | Contacts (learned / memory) |
| --- | ---: | ---: | ---: | ---: |
| Spielberg | 54.49 s | 52.80 s | 0 / 0 | 0 / 0 |
| Silverstone | 76.50 s | 75.73 s | 0 / 0 | 0 / 0 |
| Spa | DNF | DNF | 0 / 0 | 1 / 1 |
| Zandvoort | DNF | DNF | 0 / 1 | 1 / 1 |

Memory saved 2.46 seconds across the two shared finishes but did not improve
completion and added an excursion at Zandvoort. It remains opt-in.
