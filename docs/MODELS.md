# Models

Every trained model, paired with the code it runs with. Newest first.
SHAs are full 40-character commits; the Zandvoort score is the offline held-out result.

| Date | Experiment | GitHub SHA | Hugging Face SHA | Zandvoort score | Practice result |
| --- | --- | --- | --- | --- | --- |
| 2026-12-06 | E2E imitation, factory run | `455cfa537ce60b942ea786655a85414c3a48280e` | — (Modal registry only) | 0.0405 rad / 0.735 m/s replay MAE | Not run in portal |
| 2026-12-06 | E2E imitation, 40 epochs | `3b6605a46f9a6081f4f168673603a6e7eeef8482` | — (Modal only) | 0.0389 rad / 0.717 m/s MAE | Not run in portal |
| 2026-12-06 | E2E imitation, 20 epochs | `3b6605a46f9a6081f4f168673603a6e7eeef8482` | — (Modal only) | 0.0400 rad / 0.726 m/s MAE | Not run in portal |

## End-to-end imitation

Entry point: `inertia.perception.e2e_imitation:Drive`. Both renderers are
included in training (53,270 frames), with the manifest's Zandvoort split
reserved for evaluation (14,573 frames). Training used seed 42, batch size 128,
PyTorch 2.6.0 and an A10G.

A CNN predicts steering and target speed from the cropped camera, current
speed, tyre wear and count of cars ahead. Training augments colours and mirrors
images. The alternate entry point runs on CPU and reuses the default pit and
tyre strategy without changing the submission driver.

Standalone training and evaluation:

```sh
uv run modal run -m inertia.training.modal_e2e_imitation --run e2e-imitation-seed42
uv run modal volume get inertia-runs /e2e-imitation-seed42/e2e-imitation.pt <weights-dir>/e2e-imitation.pt
# Or train on a local GPU after uv sync --group train:
uv run --group train python -m inertia.training.e2e_imitation --output <weights-dir>
uv run --group train gp-sim lap --track spielberg --policy . \
  --entry-point inertia.perception.e2e_imitation:Drive --weights-dir <weights-dir>
```

Only stage `e2e-imitation.pt` for inference; `metrics.json` is experiment output.

With the [model factory](https://github.com/DxMarch/inertia/pull/14), add
`--plugin inertia.training.e2e_factory` to the train and benchmark commands:

```sh
uv run --group train python -m inertia.training --backend modal \
  --plugin inertia.training.e2e_factory train e2e-imitation --seed 42 --gpu A10G
uv run python -m inertia.training --backend modal \
  --plugin inertia.training.e2e_factory benchmark --format csv
```

Include any other registered policies' plugins in the same benchmark command.
The [factory run](https://modal.com/apps/danielm1237/main/ap-SVNNa5lVeicf7val0aTSm4)
trained for 20 epochs, publishing version `20261206-093513-a0cbb01cbfc2` under
`e2e-imitation` in Modal's `inertia-model-registry` volume. Fetch it with:

```sh
uv run python -m inertia.training --backend modal \
  fetch e2e-imitation 20261206-093513-a0cbb01cbfc2 <destination>
```

The factory benchmark ranked imitation first (0.071271), ahead of
`speed-linear` (0.082976) and `mean` (0.101327). Imitation had 0.0405 rad
steering MAE and 0.735 m/s target-speed MAE on all 14,573 held-out frames.
Factory replay does not reconstruct opponent radar; the standalone metrics
below use the recorded opponent count.

| Epochs | Modal volume `inertia-runs` checkpoint | Modal run |
| --- | --- | --- |
| 20 | `/e2e-imitation-seed42/e2e-imitation.pt` | [Run](https://modal.com/apps/danielm1237/main/ap-pnxkGTqxvq7Hy8l6sRWyoI) |
| 40 | `/e2e-imitation-seed42-40ep/e2e-imitation.pt` | [Run](https://modal.com/apps/danielm1237/main/ap-T5KdAMmSX85e7nzadkZmrp) |

| Epochs | Zandvoort render subset | Steering MAE (rad) | Speed MAE (m/s) | Steering RMSE (rad) | Speed RMSE (m/s) |
| --- | --- | --- | --- | --- | --- |
| 20 | All | 0.0400 | 0.726 | 0.0713 | 1.006 |
| 20 | Godot | 0.0475 | 0.849 | 0.0796 | 1.117 |
| 20 | NumPy | 0.0111 | 0.253 | 0.0167 | 0.318 |
| 40 | All | 0.0389 | 0.717 | 0.0678 | 0.983 |
| 40 | Godot | 0.0457 | 0.835 | 0.0756 | 1.090 |
| 40 | NumPy | 0.0123 | 0.265 | 0.0179 | 0.334 |

Public `gp-sim lap` results (default seed 0; not official practice):

| Checkpoint | Spielberg | Silverstone | Spa | Zandvoort |
| --- | --- | --- | --- | --- |
| 20 | Valid, 81.47 s | Valid, 112.85 s | Invalid; collision at 546/560 m after 130.53 s | Valid, 84.21 s |
| 40 | Valid, 81.37 s | Valid, 112.51 s | Invalid; one track excursion, 132.76 s | Invalid; collision at 256/345 m after 63.45 s |
| Factory (20) | Valid, 81.21 s | Valid, 111.72 s | Invalid; collision at 38/560 m after 10.25 s | Valid, 74.79 s |

The 40-epoch checkpoint improved aggregate offline errors but completed fewer
valid laps than either 20-epoch run. No checkpoint recorded a valid Spa lap.

The factory checkpoint took 1.61 s to import, load and warm on a local CPU.
Over 2,000 in-process calls with a 320×240 frame and four radar slots, action
latency was 2.27 ms p99 (6.33 ms max). This excludes worker transport and does
not validate the official race deadline.
