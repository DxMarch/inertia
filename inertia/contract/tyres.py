"""Compound labels in the driver interface."""

COMPOUNDS = ("soft", "medium", "hard")
DEFAULT_COMPOUND = "medium"


def validate_compound(compound: object) -> str:
    if not isinstance(compound, str) or compound not in COMPOUNDS:
        raise ValueError(f"tyre compound must be one of {', '.join(COMPOUNDS)}; got {compound!r}")
    return compound
