"""Pin the simulator used for PPO and race benchmarks."""

import hashlib
from pathlib import Path

SIM_TAG, SIM_COMMIT, SIM_DIGEST = (
    "rl-sim-botai-2026-12-06",
    "d2c29d7db6a6e9a5498a56855fc9150a300d3e3b",
    "ec515d40bf1c97930db68227138af109d6e59e08d5d044804895d53c813a4b3d",
)
SIM_ROOT = Path(__file__).resolve().parents[1] / "racesim"


def simulator_metadata() -> dict[str, str]:
    return {"simulator_tag": SIM_TAG, "simulator_commit": SIM_COMMIT, "simulator_tree_sha256": SIM_DIGEST}


def verify_simulator(root: Path = SIM_ROOT) -> None:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_file() and not any(p.startswith(".") or p == "__pycache__" for p in relative.parts):
            digest.update(relative.as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != SIM_DIGEST:
        raise RuntimeError(f"race simulator files do not match {SIM_TAG} ({SIM_COMMIT})")
