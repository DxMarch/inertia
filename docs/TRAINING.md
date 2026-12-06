# Training

## Dataset

The garage dataset, extracted to `data/gp-dataset/` (gitignored). Don't publish
or mirror it, and never upload it with weights.

| Pinned release | |
| --- | --- |
| Archive | `grand-prix-driving-dataset-expanded.zip` |
| Hugging Face revision | `06e1fb52918ce8dacbce09f97fd24e1268612b7a` |
| Size | 2,579,837,959 bytes, 40 shards, 67,843 frames |
| SHA-256 | `117be506f208c040af213bb5f9a352bba085869b53a8b009f860827d5c2af8ad` |

`manifest.json` lists every shard with its SHA-256 and the train/test split:
**train on Spielberg, Spa and Silverstone; test on Zandvoort.**

Each shard (`shards/<Circuit>_<segment>.npz`, load with `allow_pickle=False`)
holds per-frame arrays: `frames` (uint8 RGB), `speeds`, `actions` (steering rad,
target speed m/s), `tyre_wear` (NaN when solo), `pit_requests`, `has_traffic`,
`opponents_ahead`, `is_recovery`, `episode_ids`, `ticks`, `curvature_per_m`.

| Segment | Frames | Contents |
| --- | --- | --- |
| `map_reference` | 13,135 | Laps by a map-aware teacher, plus perturbed poses |
| `vision_lap`, `demo_vision_lap` | 14,455 | Laps by camera-only drivers, plus perturbations |
| `recovery`, `crash_recovery`, `corner` | 10,445 | Returning from off-line poses, near-crash restarts, tight corners |
| `race_grid`, `race_traffic_tyrewear`, `race_godot` | 17,808 | Four-car races with tyre wear and pit requests |
| `race_overtake` | 12,000 | Two-car overtakes, **older 160×120 renderer** |

## Caveats

See [DATA.md](DATA.md) for what we've measured: cameras and resolution, sky
crop, colours, teacher speed labels, frame history and the missing radar.

## Compute

There is no team GPU. We train on Modal for now; training code should also run
locally, so we can switch to a good local GPU if we get one. Training code
lives in `inertia/training/` and must never be imported by race-time code.
For local training, install PyTorch with `uv sync --group train`.

### Modal

Every team member has hackathon credits on their own personal Modal workspace,
so jobs run in whichever workspace you're logged in to. Setup, once per machine:

```sh
uv sync                              # installs the Modal client (dev group)
uv run modal setup                   # browser login
uv run modal profile current         # check it's your workspace with the credits
```

In a Claude Code cloud session there is no browser login: set `MODAL_TOKEN_ID`
and `MODAL_TOKEN_SECRET` as environment variables of the cloud environment
(a revocable token from `modal token new`), allow `api.modal.com`,
`api.modal2.com` and `clobber.modal-storage.com` (volume file downloads), and
start a new session. The proxy can't inject Modal's token
headers, and the client needs the `api-proxy-support` extra (in the dev group)
to reach Modal through the session's proxy.

Upload the dataset to a Modal Volume once per workspace, so jobs don't
re-upload 2.4 GB. It stays private to that workspace:

```sh
uv run modal volume create inertia-dataset
uv run modal volume put inertia-dataset data/gp-dataset /gp-dataset
uv run modal volume ls inertia-dataset /gp-dataset
```

Jobs mount the volume and read `/gp-dataset/manifest.json` and `/gp-dataset/shards/`.
How to launch a training job will be documented with the Modal app itself.

## Evaluation

Evaluate offline on Zandvoort, then drive local laps and races in our simulator
on its Godot camera (see [SIMULATOR.md](SIMULATOR.md)). Model input is always
160×120 (Godot frames averaged down 2×). The CPU camera (`--camera cpu`) draws
the track differently, so a model trained only on Godot frames may behave
differently there (see [DATA.md](DATA.md#cameras)).
