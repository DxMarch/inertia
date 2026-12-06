"""Where training tools keep local state that never goes into git.

`INERTIA_WORK` (optional) points at a shared work directory with `mlflow/`, `weights_runs/` and
`dagger_data/`; without it everything lands in the gitignored `runs/` folder of this repo.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("INERTIA_WORK") or REPO / "runs")
TRACKS = ["Spielberg", "Silverstone", "Spa", "Zandvoort"]
