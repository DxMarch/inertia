"""Tyre compounds, wear and grip for the local race (see docs/SIMULATOR.md#race).

Compound specs are the contestant template's `DEFAULT_COMPOUND_SPECS`
(participants/tyre_strategy.py): grip falls linearly from `peak_grip` to
`worn_grip` with wear, with an extra drop past `cliff_wear`. Wear grows with
distance, more under lateral load (`MechanicsConfig.tyre_wear_lateral_weight`).
"""

from dataclasses import dataclass, field

from simulation.grand_prix.tyres import COMPOUNDS, DEFAULT_COMPOUND

COMPOUND_SPECS: dict[str, dict[str, float]] = {
    "soft": {"peak_grip": 1.08, "worn_grip": 0.56, "wear_rate": 1.55, "cliff_wear": 0.68, "cliff_drop": 0.18},
    "medium": {"peak_grip": 1.00, "worn_grip": 0.65, "wear_rate": 1.00, "cliff_wear": 0.78, "cliff_drop": 0.12},
    "hard": {"peak_grip": 0.94, "worn_grip": 0.74, "wear_rate": 0.62, "cliff_wear": 0.88, "cliff_drop": 0.08},
}
LATERAL_REFERENCE_MPS2 = 4.0  # lateral load at which wear rises by `lateral_weight`
MIN_GRIP = 0.35


def grip_at_wear(compound: str, wear: float) -> float:
    """Grip relative to a fresh medium tyre."""
    spec = COMPOUND_SPECS[compound]
    wear = min(1.0, max(0.0, wear))
    grip = spec["peak_grip"] - (spec["peak_grip"] - spec["worn_grip"]) * wear
    if wear > spec["cliff_wear"]:
        over = (wear - spec["cliff_wear"]) / (1.0 - spec["cliff_wear"])
        grip -= spec["cliff_drop"] * over * over
    return max(MIN_GRIP, grip)


@dataclass
class TyreSet:
    compound: str = DEFAULT_COMPOUND
    wear: float = 0.0
    distance_m: float = 0.0
    compounds_used: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.compound not in COMPOUNDS:
            raise ValueError(f"tyre compound must be one of {', '.join(COMPOUNDS)}")
        if self.compound not in self.compounds_used:
            self.compounds_used.append(self.compound)

    @property
    def grip(self) -> float:
        return grip_at_wear(self.compound, self.wear)

    def run(
        self, distance_m: float, lateral_mps2: float, wear_per_m: float, lateral_weight: float, degradation: float
    ) -> None:
        load = 1.0 + lateral_weight * abs(lateral_mps2) / LATERAL_REFERENCE_MPS2
        rate = COMPOUND_SPECS[self.compound]["wear_rate"]
        self.wear = min(1.0, self.wear + wear_per_m * distance_m * load * degradation * rate)
        self.distance_m += distance_m

    def change(self, compound: str) -> None:
        if compound not in COMPOUNDS:
            raise ValueError(f"tyre compound must be one of {', '.join(COMPOUNDS)}")
        self.compound, self.wear, self.distance_m = compound, 0.0, 0.0
        if compound not in self.compounds_used:
            self.compounds_used.append(compound)
