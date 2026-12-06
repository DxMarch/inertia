"""Pin the simulator used for PPO and race benchmarks."""

import hashlib
from pathlib import Path

SIM_TAG, SIM_COMMIT, SIM_DIGEST = (
    "rl-sim-multicar-2026-12-06-v5",
    "0465daf8461033d2e48522de726c1a49a482201c",
    "95da5c381a1cbd80b5236a871c10448800efb8836bb7343b98c4902bd6fe3dcf",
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
