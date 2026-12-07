"""Load drivers from policy directories, including other checkouts of this repository."""

import sys
from pathlib import Path
from typing import Any

from simulation.grand_prix.cli import load_driver

_loaded_from: Path | None = None


def load_policy(directory: Path, entry_point: str = "driver:Drive", weights_dir: Path | None = None) -> Any:
    """Construct and `load` a driver; returns the driver object (not its bound `drive`).

    A policy directory may carry its own `inertia` package (another branch or an older commit).
    Before loading from a new directory, its modules are dropped from `sys.modules` so the
    policy imports its own copy; drivers already built keep the modules they imported. The race
    simulator and the organizers' package (`simulation`, which holds the policy types) stay shared.
    """
    global _loaded_from
    directory = directory.resolve()
    module = entry_point.partition(":")[0].replace(".", "/")
    if not ((directory / f"{module}.py").is_file() or (directory / module / "__init__.py").is_file()):
        raise FileNotFoundError(f"no {module} module in policy directory {directory}")
    if directory != _loaded_from:
        tops = {"inertia", "driver", module.split("/")[0]}  # and a custom entry point's own package
        for name in [m for m in sys.modules if m.split(".")[0] in tops]:
            if not name.startswith("inertia.racesim"):  # shared, like the runner's
                del sys.modules[name]
        sys.modules.pop("inertia", None)
        _loaded_from = directory
    drive = load_driver(directory, entry_point, weights_dir.resolve() if weights_dir else None)
    return getattr(drive, "__self__", drive)
