"""Race-time driver behind the official `driver:Drive` entry point.

Racing-line experiment: on the four public circuits we follow a precomputed
racing line from a pose tracked on the map (`inertia/racing_line/`); on unknown
circuits, or while the pose is lost, the camera-only `cv_planner` drives. The
rule-based tyre strategy chooses the starting compound and pit stops. It needs
no weights. Once a stop is requested we keep requesting it until the mandatory
stop is served.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simulation.grand_prix.policy import Action, Observation

from inertia.racing_line.driver import RacingLineDriver
from inertia.strategy.tyre_strategy import choose_starting_tyre, recommend_pit_action


class Driver:
    def __init__(self) -> None:
        self.planner = RacingLineDriver()
        self.track_length_m = 400.0
        self.pit_compound: str | None = None

    def load(self, weights_dir: Path | None) -> None:
        # No learned weights; any staged files are ignored.
        self.pit_compound = None
        self.planner.preload()

    def choose_starting_tyre(self, race_info: Mapping[str, Any]) -> str:
        self.track_length_m = float(race_info.get("track_length_m", 400.0))
        self.planner.set_race_info(race_info)
        return choose_starting_tyre(race_info)

    def drive(self, observation: Observation) -> Action:
        steering, target_speed = self.planner.drive(observation)
        pit_request, pit_compound = self._pit(observation)
        return Action(steering, target_speed, pit_request, pit_compound)

    def _pit(self, observation: Observation) -> tuple[bool, str | None]:
        situation = observation.situation
        if situation is None:
            return False, None
        if situation.mandatory_stop_served:
            self.pit_compound = None
            return recommend_pit_action(observation, track_length_m=self.track_length_m)
        if self.pit_compound is None:
            request, compound = recommend_pit_action(observation, track_length_m=self.track_length_m)
            if request and compound is not None:
                self.pit_compound = compound
        if self.pit_compound is not None:
            return True, self.pit_compound
        return False, None
