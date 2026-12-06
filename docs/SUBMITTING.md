# Submitting

Each round pins two exact commits in the
[team garage](https://cognition-grand-prix.vercel.app/garage) (Event rounds → Submit):

| Artifact | Repository root URL | Commit |
| --- | --- | --- |
| Source | `https://github.com/DxMarch/inertia` | Full 40-character SHA |
| Weights | `https://huggingface.co/brooom/inertia-weights` | Full 40-character SHA |

Use root URLs, not file or branch links. Both repos are public and the weights
repo must never be gated. Later pushes don't change a submitted entry.

## Weights

- The weights repo holds only what `load(weights_dir)` reads, at its root.
  The required files depend on the [selected policy](DRIVER.md#select-a-policy);
  the tuned classical fallback needs no weights.
- Upload one Hugging Face commit per trained model:
  `uvx --from huggingface_hub hf upload brooom/inertia-weights <folder> . --commit-message "<message>"`.
- The commit message names the experiment and the GitHub SHA the weights were
  trained and tested with, because weights only work with code that knows their format.
- Record every pair in [MODELS.md](MODELS.md).

## Code

- Experiments get their own GitHub branch; merge what proves itself into `main`.
- CI (ruff, mypy, unit tests, a local Spielberg lap) must pass on the submitted commit.

## Round checklist

1. Pick the best pair from [MODELS.md](MODELS.md), with a known-good fallback.
2. Submit both pins before practice opens.
3. In the 15-minute practice window, check the run completes a lap, pits, and
   stays within the action deadline. Download the telemetry.
4. If it fails, resubmit the fallback before the lock.
5. Add the practice result to [MODELS.md](MODELS.md).
