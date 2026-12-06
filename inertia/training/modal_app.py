"""Remote execution of the factory against the private workspace volumes."""

import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import modal
from modal.types import FileEntryType

from inertia.perception.learned import CHECKPOINT
from inertia.training.benchmark import ReplayEvaluator, Result, rank_models
from inertia.training.dataset import Dataset
from inertia.training.factory import train_model
from inertia.training.model_registry import ModelRecord, ModelRegistry, path_component
from inertia.training.policies import registry
from inertia.training.race_benchmark import RaceJob as PinnedRaceJob
from inertia.training.race_benchmark import RaceResult as PinnedRaceResult
from inertia.training.race_benchmark import run_registered_race as run_pinned_race
from inertia.training.races import RaceJob, RaceResult, run_registered_race
from inertia.training.solo import LapJob, LapResult, run_registered_lap

app = modal.App("inertia-model-factory")
DEFAULT_GPU = "L4"
dataset_volume = modal.Volume.from_name("inertia-dataset")
model_volume = modal.Volume.from_name("inertia-model-registry", create_if_missing=True)
dataset_root = Path("/dataset/gp-dataset")
model_root = Path("/registry")
volumes: dict[str | PurePosixPath, modal.Volume | modal.CloudBucketMount] = {
    "/dataset": dataset_volume,
    str(model_root): model_volume,
}
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_sync(str(Path(__file__).resolve().parents[2]), groups=["dev", "train"])
    .add_local_python_source("inertia", ignore=[])
)


@app.function(image=image, volumes=volumes, timeout=12 * 3600, memory=65536, cpu=16, gpu=DEFAULT_GPU)
def train_remote(
    policy: str,
    plugins: list[str],
    seed: int,
    resume_actor: bytes | None = None,
    learned_base_checkpoint: bytes | None = None,
) -> ModelRecord:
    dataset_volume.reload()
    model_volume.reload()
    with TemporaryDirectory() as temp:
        source = None
        if resume_actor is not None:
            source = Path(temp) / "actor.pt"
            source.write_bytes(resume_actor)
        learned_base = None
        if policy == "learned-residual-ppo":
            from inertia.training.learned_ppo import BASE_VERSION

            if learned_base_checkpoint is not None:
                learned_base = Path(temp) / CHECKPOINT
                learned_base.write_bytes(learned_base_checkpoint)
            else:
                learned_base = model_root / "learned-perception" / BASE_VERSION / "weights" / CHECKPOINT
                if not learned_base.is_file():
                    raise FileNotFoundError(f"missing {learned_base}; pass --learned-base with the PR #17 checkpoint")
        record = train_model(
            registry(plugins)[policy],
            Dataset.open(dataset_root),
            ModelRegistry(model_root),
            seed,
            resume_actor=source,
            learned_base=learned_base,
        )
    model_volume.commit()
    return record


@app.function(image=image, volumes=volumes, timeout=3600, memory=16384, cpu=4)
def benchmark_remote(plugins: list[str], policies: list[str] | None) -> tuple[list[Result], list[str]]:
    dataset_volume.reload()
    model_volume.reload()
    return rank_models(
        registry(plugins),
        ModelRegistry(model_root),
        ReplayEvaluator(Dataset.open(dataset_root).test),
        policies=policies,
    )


@app.function(image=image, volumes={str(model_root): model_volume}, timeout=1800, memory=8192, cpu=2)
def lap_remote(job: LapJob, plugins: list[str], cutoff_s: float) -> LapResult:
    model_volume.reload()
    return run_registered_lap(job, registry(plugins), ModelRegistry(model_root), cutoff_s)


@app.function(image=image, volumes={str(model_root): model_volume}, timeout=1800, memory=8192, cpu=2)
def race_remote(job: RaceJob, plugins: list[str]) -> RaceResult:
    model_volume.reload()
    return run_registered_race(job, registry(plugins), ModelRegistry(model_root))


@app.function(image=image, volumes={str(model_root): model_volume}, timeout=1800, memory=8192, cpu=2)
def pinned_race_remote(job: PinnedRaceJob, plugins: list[str], cutoff_s: float) -> PinnedRaceResult:
    model_volume.reload()
    return run_pinned_race(job, registry(plugins), ModelRegistry(model_root), cutoff_s)


def list_remote() -> list[ModelRecord]:
    records = []
    for entry in model_volume.iterdir("/", recursive=True):
        path = Path(entry.path.lstrip("/"))
        if (
            entry.type == FileEntryType.FILE
            and len(path.parts) == 3
            and path.name == "metadata.json"
            and not any(part.startswith(".") for part in path.parts)
        ):
            records.append(ModelRecord(**json.loads(b"".join(model_volume.read_file(entry.path)))))
    return sorted(records, key=lambda record: (record.policy, record.version))


def fetch_remote(policy: str, version: str, destination: Path) -> None:
    source = Path(path_component(policy)) / path_component(version)
    entries = model_volume.listdir(source.as_posix(), recursive=True)
    if not any(Path(entry.path.lstrip("/")) == source / "metadata.json" for entry in entries):
        raise FileNotFoundError(source)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        (stage / "weights").mkdir()
        for entry in entries:
            relative = Path(entry.path.lstrip("/")).relative_to(source)
            if ".." in relative.parts:
                raise ValueError(f"unexpected file path: {entry.path}")
            target = stage / relative
            if entry.type == FileEntryType.DIRECTORY:
                target.mkdir(parents=True, exist_ok=True)
            elif entry.type == FileEntryType.FILE:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("wb") as file:
                    model_volume.read_file_into_fileobj(entry.path, file)
            else:
                raise ValueError(f"unsupported model artifact: {entry.path}")
        stage.rename(destination)
