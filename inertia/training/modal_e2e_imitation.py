"""Modal launcher for the end-to-end imitation experiment."""

from pathlib import Path

import modal

app = modal.App("inertia-e2e-imitation")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy>=1.26,<3", "torch==2.6.0")
    .add_local_python_source("inertia")
)
dataset = modal.Volume.from_name("inertia-dataset")
runs = modal.Volume.from_name("inertia-runs", create_if_missing=True)


@app.function(image=image, gpu="A10G", memory=8192, timeout=3600, volumes={"/dataset": dataset, "/runs": runs})
def train_remote(run: str, epochs: int, batch_size: int, seed: int) -> None:
    from inertia.training.e2e_imitation import train

    if not run or Path(run).name != run or run in {".", ".."}:
        raise ValueError("run must be a single directory name")
    output = Path("/runs") / run
    if output.exists():
        raise FileExistsError(output)
    train(Path("/dataset/gp-dataset"), output, epochs, batch_size, seed, "cuda")
    runs.commit()


@app.local_entrypoint()
def main(run: str, epochs: int = 20, batch_size: int = 128, seed: int = 42) -> None:
    train_remote.remote(run, epochs, batch_size, seed)
