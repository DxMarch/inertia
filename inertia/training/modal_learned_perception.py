"""Run the steering/curvature trainer with a private Modal dataset volume."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import modal

app = modal.App("inertia-learned-perception")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy>=1.26,<3", "torch==2.6.0", extra_index_url="https://download.pytorch.org/whl/cu124")
    .add_local_python_source("inertia")
)
dataset = modal.Volume.from_name("inertia-dataset")
runs = modal.Volume.from_name("inertia-runs", create_if_missing=True)


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=12288,
    timeout=3600,
    volumes={"/dataset": dataset, "/runs": runs},
)
def fit(epochs: int, run_id: str) -> None:
    from inertia.training.learned_perception import train

    if not run_id or not run_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError("run_id must contain only letters, numbers, hyphens or underscores")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    output = Path("/runs") / run_id
    output.mkdir(exist_ok=False)
    train(Path("/dataset/gp-dataset"), output, epochs=epochs, device="cuda")
    runs.commit()


@app.local_entrypoint()
def main(epochs: int = 18, run_id: str = "") -> None:
    if not run_id:
        run_id = f"learned-perception-{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid4().hex[:12]}"
    print(f"Run ID: {run_id}", flush=True)
    fit.remote(epochs, run_id)
