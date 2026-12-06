from pathlib import Path

EVENT_TRACKS = ("Spielberg", "Silverstone", "Spa", "Zandvoort")
TRACKS_ROOT = Path(__file__).resolve().parent / "tracks"
TRACK_NAMES = {name.casefold(): name for name in EVENT_TRACKS}


def track_name(name: str) -> str:
    try:
        return TRACK_NAMES[name.casefold()]
    except KeyError:
        raise ValueError(f"track must be one of {', '.join(EVENT_TRACKS)}") from None
