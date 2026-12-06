"""Load our race-time driver for simulator tooling."""

from pathlib import Path
from typing import Any

from inertia.policy.cnn_driver import Driver
from inertia.strategy.traffic import TrafficLayer


def load_driver(weights_dir: Path, **overrides: Any) -> Driver:
    """Our `Driver` with `driver_config.json` from `weights_dir`, plus config overrides.

    Simulator rollouts use phase "practice", so the practice probe is always switched off.
    """
    driver = Driver()
    driver.load(Path(weights_dir))
    driver.config.update({key: float(value) for key, value in overrides.items()})
    driver.config["practice_probe"] = 0.0
    driver.traffic = TrafficLayer(driver.config)
    return driver
