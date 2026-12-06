"""The runner's policy types (`Observation`, `Action` and the rest).

The race runner provides the official `simulation.grand_prix.policy` and only accepts its own
`Action`, so race-time code imports from here: the official module when it is installed, our
copy (`policy.py`, from the organizers' public simulator, GPL-3.0) otherwise.
"""

try:
    from simulation.grand_prix.policy import (
        Action,
        CarState,
        FrameHistory,
        Observation,
        OpponentReading,
        RaceSituation,
    )
except ModuleNotFoundError:  # local runs: same classes, our copy
    from inertia.contract.policy import (
        Action,
        CarState,
        FrameHistory,
        Observation,
        OpponentReading,
        RaceSituation,
    )

__all__ = ["Action", "CarState", "FrameHistory", "Observation", "OpponentReading", "RaceSituation"]
