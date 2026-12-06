"""Use the garage camera preset without modifying the pinned simulator."""

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from inertia.racesim import race
from inertia.racesim.camera import Look


class _DatasetLook(Look):
    @classmethod
    def sample(cls, rng: np.random.Generator, style: str = "server") -> Look:
        # Keep the opponent draws unchanged when switching the camera.
        Look.sample(rng)
        return Look.dataset()


@contextmanager
def dataset_look() -> Iterator[None]:
    with patch.object(race, "Look", _DatasetLook):
        yield
