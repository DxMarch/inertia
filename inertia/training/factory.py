"""Train a registered driver on the training circuits and publish its weights."""

from datetime import UTC, datetime
from uuid import uuid4

from inertia.training.benchmark import ReplayEvaluator, evaluate
from inertia.training.dataset import Dataset
from inertia.training.model_registry import ModelRecord, ModelRegistry, write_record
from inertia.training.policies import PolicySpec


def train_model(spec: PolicySpec, dataset: Dataset, models: ModelRegistry, seed: int = 0) -> ModelRecord:
    now = datetime.now(UTC)
    version = f"{now:%Y%m%d-%H%M%S}-{uuid4().hex[:12]}"
    with models.stage(spec.name, version) as stage:
        weights = stage / "weights"
        spec.train(dataset.train, weights, seed=seed)
        evaluation = evaluate(spec, weights, ReplayEvaluator(dataset.test))
        record = ModelRecord(
            spec.name,
            version,
            now.isoformat(),
            seed,
            dataset.manifest_sha256,
            {"score": evaluation.score, **evaluation.metrics},
        )
        write_record(stage, record)
    return record
