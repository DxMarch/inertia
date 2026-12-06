"""A local Grand Prix race: tyres, a physical pit lane and damage (one car).

Recreates the race server's mechanics from what the public repos show
(docs/SIMULATOR.md#race): `MechanicsConfig` names and defaults from the
template's dataset generator, compound specs from its tyre strategy, the
observation and action contract from `simulation.grand_prix.policy`, and the
pit-lane hook in the public runoff code. Opponents, contact and slipstream are
a separate feature.

Rules:
- Pit stop: a `pit_request` on any tick queues a stop (and `pit_compound` picks
  the next tyres). The car takes the next forward pass of the pit entry while
  the pit window is open; the simulator then drives it down the lane at the pit
  speed limit, stops it at its box for `pit_stop_s`, fits new tyres and lets the
  policy drive again once it has rejoined.
- A car that finishes without a stop, or on one dry compound, is disqualified
  when `mandatory_pit` is set.
- Barrier hits add damage by barrier type and impact speed; damage caps top
  speed, and full damage retires the car. Marshals put a car that hit a barrier
  back on the track after `recovery_s`.
"""

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from simulation.grand_prix.policy import Action, CarState, FrameHistory, Observation, RaceSituation
from simulation.grand_prix.race import TrackGeometry
from simulation.grand_prix.runoff import BARRIER_DAMAGE_PCT, wheel_track_excesses
from simulation.grand_prix.time_trial import coerce_action
from simulation.grand_prix.tyres import COMPOUNDS, DEFAULT_COMPOUND

from inertia.sim import circuits, render
from inertia.sim.pit import PitLane
from inertia.sim.tyres import COMPOUND_SPECS, TyreSet

Policy = Callable[[Observation], Any]


@dataclass(frozen=True)
class MechanicsConfig:
    """Field names as the private `simulation.grand_prix.race.MechanicsConfig`."""

    mandatory_pit: bool = True
    pit_window_start_lap: int = 2
    pit_window_end_lap: int = 9
    tyre_wear_per_m: float = 0.00022  # the template's estimate for races of 8+ laps
    tyre_wear_lateral_weight: float = 0.5
    worn_tyre_grip_fraction: float = 0.65  # medium at full wear; see tyres.COMPOUND_SPECS
    pit_entry_s_m: float | None = None  # None: 18 m before the line
    # Not in the public API; scaled from a real race.
    pit_speed_limit_mps: float = 2.0
    pit_stop_s: float = 2.5
    track_degradation: float = 1.0
    track_abrasion: float = 1.0
    recovery_s: float = 3.0
    damage_speed_cap: float = 0.5  # top speed falls by this fraction at full damage


@dataclass(frozen=True)
class RaceConfig:
    track: str = "spielberg"
    laps: int = 10
    seed: int = 0
    camera: str = "godot"  # godot or cpu
    style: str = "race"
    camera_width: int = 320
    camera_height: int = 240
    max_duration_s: float | None = None  # None: 240 s per lap
    speed_limit_mps: float = 8.0
    physics_timestep_s: float = 0.01
    control_hz: float = 20.0
    mechanics: MechanicsConfig = field(default_factory=MechanicsConfig)


@dataclass
class RaceResult:
    summary: dict[str, Any]
    trace: dict[str, list[Any]]


class _Camera:
    """The configured camera, drawing the pit lane too when it is the Godot one."""

    def __init__(self, circuit: circuits.Circuit, assets: Any, lane: PitLane, config: RaceConfig) -> None:
        self.godot: Any = None
        if config.camera == "godot":
            from inertia.sim.godot.camera import CameraSpec, GodotCamera

            self.godot = GodotCamera(
                circuit.centerline,
                camera_seed=config.seed,
                style=config.style,
                runoff=assets.runoff,
                spec=CameraSpec(width=config.camera_width, height=config.camera_height),
                pit_lane=lane,
            )
        else:
            look = render.palette("local")
            texture, origin = render.TextureBuilder(circuit.centerline, assets.runoff).paint(look, config.seed)
            self.cpu = render.camera(texture, origin, look, config.camera_width, config.camera_height)

    def render(self, x: float, y: float, yaw: float) -> np.ndarray:
        frame: np.ndarray = self.godot.render(x, y, yaw) if self.godot else self.cpu.render(x, y, yaw)
        return frame

    def close(self) -> None:
        if self.godot:
            self.godot.close()


def race_info(geometry: TrackGeometry, config: RaceConfig) -> dict[str, Any]:
    """What `choose_starting_tyre(race_info)` receives (template SUBMISSION.md)."""
    m = config.mechanics
    return {
        "track_length_m": geometry.length_m,
        "total_laps": config.laps,
        "track_degradation": m.track_degradation,
        "track_abrasion": m.track_abrasion,
        "available_compounds": list(COMPOUNDS),
        "compounds": COMPOUND_SPECS,
        "pit_window_start_lap": m.pit_window_start_lap,
        "pit_window_end_lap": m.pit_window_end_lap,
        "mandatory_pit": m.mandatory_pit,
        "mandatory_two_compounds": m.mandatory_pit,
    }


def _make_env(assets: Any, config: RaceConfig, lane: PitLane, in_lane: Callable[[], bool]) -> Any:
    env = gym.make(
        "f1tenth_gym:f1tenth-v0",
        config={
            "map": assets.track,
            "seed": config.seed,
            "num_agents": 1,
            "timestep": config.physics_timestep_s,
            "model": "st",
            "integrator": "rk4",
            "control_input": ["speed", "steering_angle"],
            "observation_config": {"type": "original"},
        },
    )
    assets.runoff.install(env, pit_lane=lambda: lane if in_lane() else None)
    return env


def run_race(
    policy: Policy,
    config: RaceConfig,
    *,
    starting_tyre: Callable[[dict[str, Any]], str] | None = None,
    on_tick: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
) -> RaceResult:
    """Race `config.laps` laps alone. `on_tick(frame, state)` sees every control tick (for video)."""
    m = config.mechanics
    circuit = circuits.load(config.track)
    assets = circuits.to_assets(circuit)
    geometry = TrackGeometry(*assets.centerline_widths.T)
    length = geometry.length_m
    lane = PitLane.build(geometry, m.pit_entry_s_m)
    lane_track = lane.occupancy(assets.track)
    info = race_info(geometry, config)
    compound = DEFAULT_COMPOUND
    if starting_tyre is not None:
        chosen = starting_tyre(info)
        compound = chosen if chosen in COMPOUNDS else DEFAULT_COMPOUND
    tyres = TyreSet(compound)

    # Pit state: none → queued → lane (driven by the simulator) → stopped → lane → none.
    pit: dict[str, Any] = {"status": "none", "requested": False, "compound": None, "stops": 0, "stop_left_s": 0.0}
    stops: list[dict[str, Any]] = []
    in_lane = [False]
    camera = _Camera(circuit, assets, lane, config)
    env = _make_env(assets, config, lane, lambda: in_lane[0])
    agent = env.unwrapped.sim.agents[0]
    base_params = dict(agent.params)
    interval = round(1 / (config.physics_timestep_s * config.control_hz))
    dt = config.physics_timestep_s
    max_s = config.max_duration_s or 240.0 * config.laps
    history = FrameHistory()
    trace: dict[str, list[Any]] = {}
    latencies: list[float] = []

    def set_lane_map(inside: bool) -> None:
        if in_lane[0] != inside:
            agent.scan_simulator.set_map(lane_track if inside else assets.track)
            in_lane[0] = inside

    laps, traveled, elapsed = 0, 0.0, 0.0
    lap_times: list[float] = []
    lap_start = 0.0
    damage, strikes, off_track, collisions = 0.0, 0, False, 0
    recovery_left = 0.0
    status, reason = "running", "max_duration"
    x0, y0, yaw0 = geometry.point_at(0.0)
    try:
        state, _ = env.reset(seed=config.seed, options={"poses": np.array([[x0, y0, yaw0]])})
        previous_s = geometry.project(x0, y0).s_m
        control = np.zeros((1, 2))
        yaw_prev = yaw0
        for step in range(math.floor(max_s / dt)):
            x, y, yaw, speed = (float(state[k][0]) for k in ("poses_x", "poses_y", "poses_theta", "linear_vels_x"))
            lap = min(laps + 1, config.laps)
            window = m.pit_window_start_lap <= lap <= m.pit_window_end_lap
            if step % interval == 0:
                tick = step // interval
                frame = camera.render(x, y, yaw)
                served = pit["stops"] > 0
                two = len(set(tyres.compounds_used)) >= 2
                situation = RaceSituation(
                    position=1,
                    lap=lap,
                    total_laps=config.laps,
                    gap_ahead_m=None,
                    gap_behind_m=None,
                    grip_fraction=tyres.grip,
                    pit_window_open=window,
                    pit_status=str(pit["status"]),
                    pit_requested=bool(pit["requested"]),
                    mandatory_stop_served=served,
                    tyre_compound=tyres.compound,
                    tyre_age_laps=tyres.distance_m / length,
                    compounds_used=tuple(tyres.compounds_used),
                    track_degradation=m.track_degradation,
                    track_abrasion=m.track_abrasion,
                    pit_compound_requested=pit["compound"],
                    two_compound_satisfied=two,
                )
                car_state = CarState(
                    damage_fraction=damage,
                    tyre_wear=tyres.wear,
                    track_limit_strikes=strikes,
                    tyre_compound=tyres.compound,
                )
                observation = Observation(
                    frame,
                    speed,
                    tick,
                    "race",
                    tyre_wear=tyres.wear,
                    situation=situation,
                    car_state=car_state,
                    previous_frame=history.advance(frame, tick),
                )
                started = time.perf_counter()
                try:
                    raw = policy(observation)
                    action: Action = coerce_action(raw)  # keeps only steering and speed
                    pit_request = bool(getattr(raw, "pit_request", False))
                    pit_compound = getattr(raw, "pit_compound", None)
                except (TypeError, ValueError, OverflowError):
                    status, reason = "dnf", "invalid_action"
                    break
                latencies.append((time.perf_counter() - started) * 1000)
                if pit_request and pit["status"] == "none" and not pit.get("served_box"):
                    pit["requested"], pit["status"] = True, "queued"
                    pit["compound"] = pit_compound if pit_compound in COMPOUNDS else None
                cap = config.speed_limit_mps * (1 - m.damage_speed_cap * damage)
                steer, target = action.steering_rad, min(action.target_speed_mps, cap)
                if pit["status"] in ("lane", "stopped"):
                    steer, target = _pit_driver(lane, x, y, yaw, speed, pit, m)
                if recovery_left > 0:
                    steer, target = 0.0, 0.0
                control = np.array([[steer, target]])
                row = {
                    "tick": tick,
                    "t": elapsed,
                    "x": x,
                    "y": y,
                    "yaw": yaw,
                    "speed": speed,
                    "lap": lap,
                    "steer": steer,
                    "target": target,
                    "compound": tyres.compound,
                    "wear": tyres.wear,
                    "grip": tyres.grip,
                    "damage": damage,
                    "pit_status": pit["status"],
                    "strikes": strikes,
                }
                for key, value in row.items():
                    trace.setdefault(key, []).append(value)
                if on_tick is not None:
                    on_tick(frame, row | {"lap_times": list(lap_times), "laps": config.laps})

            # Tyre grip scales friction; the runoff hook multiplies in the surface's grip.
            agent.params = dict(base_params, mu=base_params["mu"] * tyres.grip)
            if pit["status"] == "stopped" or recovery_left > 0:
                agent.state[3] = 0.0
            # The gym reports done after two of its own laps; only our lap count ends the race.
            state, *_ = env.step(control)
            elapsed = (step + 1) * dt
            x, y, yaw, speed = (float(state[k][0]) for k in ("poses_x", "poses_y", "poses_theta", "linear_vels_x"))
            yaw_rate = math.remainder(yaw - yaw_prev, math.tau) / dt
            yaw_prev = yaw
            tyres.run(
                abs(speed) * dt, speed * yaw_rate, m.tyre_wear_per_m, m.tyre_wear_lateral_weight, m.track_degradation
            )

            if recovery_left > 0:
                recovery_left -= dt
                if recovery_left <= 0:
                    rx, ry, ryaw = geometry.point_at(previous_s)
                    state, _ = env.reset(seed=config.seed, options={"poses": np.array([[rx, ry, ryaw]])})
                    yaw_prev = ryaw
                continue
            if bool(state["collisions"][0]):
                collisions += 1
                projection = geometry.project(x, y)
                barrier = assets.runoff.profiles[
                    assets.runoff.edges[projection.segment_index, int(projection.lateral_m >= 0)]
                ].barrier
                impact = abs(float(control[0, 1])) if speed == 0 else abs(speed)
                damage = min(1.0, damage + BARRIER_DAMAGE_PCT[barrier] / 100 * min(1.0, (impact / 8.0) ** 2) + 0.05)
                if damage >= 1.0:
                    status, reason = "dnf", "damage"
                    break
                recovery_left = m.recovery_s
                set_lane_map(False)
                if pit["status"] in ("lane", "stopped"):
                    pit["status"] = "queued"
                continue

            s = geometry.project(x, y).s_m
            step_s = (s - previous_s + length / 2) % length - length / 2
            if pit["status"] == "queued" and window and lane.passed_entry(previous_s, s, length):
                pit["status"] = "lane"
                set_lane_map(True)
            previous_s = s
            traveled += step_s
            if pit["status"] in ("lane", "stopped"):
                _advance_pit(lane, x, y, speed, pit, tyres, stops, m, dt, elapsed, lap)
                if pit["status"] == "none":
                    set_lane_map(False)
            else:
                excess = max(wheel_track_excesses(x, y, yaw, _projector(geometry), geometry.width_at, base_params))
                outside = excess > 1e-12
                if outside and not off_track:
                    strikes += 1
                off_track = outside
            if traveled >= (laps + 1) * length:
                laps += 1
                lap_times.append(round(elapsed - lap_start, 3))
                lap_start = elapsed
                if laps >= config.laps:
                    status, reason = "finished", "finished"
                    break
    finally:
        env.close()
        camera.close()

    two = len(set(tyres.compounds_used)) >= 2
    if status == "finished" and m.mandatory_pit and (not stops or not two):
        status, reason = "disqualified", "no_stop" if not stops else "one_compound"
    summary: dict[str, Any] = {
        "track": circuit.name,
        "camera": config.camera,
        "style": config.style if config.camera == "godot" else None,
        "status": "classified" if status == "finished" else status,
        "reason": reason,
        "laps": laps,
        "total_laps": config.laps,
        "race_time_s": round(elapsed, 3),
        "lap_times_s": lap_times,
        "best_lap_s": min(lap_times) if lap_times else None,
        "starting_tyre": compound,
        "compounds_used": tyres.compounds_used,
        "pit_stops": stops,
        "final_tyre_wear": round(tyres.wear, 3),
        "damage_fraction": round(damage, 3),
        "barrier_hits": collisions,
        "track_limit_strikes": strikes,
        "drive_ms": _percentiles(latencies),
        "mechanics": asdict(m),
    }
    return RaceResult(summary, trace)


def _projector(geometry: TrackGeometry) -> Callable[[float, float], tuple[float, float]]:
    def project(x: float, y: float) -> tuple[float, float]:
        projection = geometry.project(x, y)
        return projection.s_m, projection.lateral_m

    return project


def _pit_driver(
    lane: PitLane, x: float, y: float, yaw: float, speed: float, pit: dict[str, Any], m: MechanicsConfig
) -> tuple[float, float]:
    """The simulator's pit driver: pure pursuit along the lane, braking for the box."""
    distance, _ = lane.project(x, y)
    gx, gy, _ = lane.point_at(distance + 0.6 + 0.1 * speed)
    dx, dy = gx - x, gy - y
    lateral = -math.sin(yaw) * dx + math.cos(yaw) * dy
    steer = float(np.clip(math.atan(0.33 * 2 * lateral / max(dx * dx + dy * dy, 0.05)), -0.4, 0.4))
    if pit["status"] == "stopped":
        return steer, 0.0
    target = m.pit_speed_limit_mps
    to_box = lane.box_m - distance
    if not pit.get("served_box"):  # past the box the target is 0, so the car stops there
        target = min(target, math.sqrt(2 * 3.0 * max(to_box, 0.0)))
    return steer, max(target, 0.0)


def _advance_pit(
    lane: PitLane,
    x: float,
    y: float,
    speed: float,
    pit: dict[str, Any],
    tyres: TyreSet,
    stops: list[dict[str, Any]],
    m: MechanicsConfig,
    dt: float,
    elapsed: float,
    lap: int,
) -> None:
    distance, _ = lane.project(x, y)
    if pit["status"] == "lane" and not pit.get("served_box") and distance >= lane.box_m - 0.08 and speed < 0.15:
        pit["status"], pit["stop_left_s"], pit["entered_s"] = "stopped", m.pit_stop_s, elapsed
    elif pit["status"] == "stopped":
        pit["stop_left_s"] -= dt
        if pit["stop_left_s"] <= 0:
            new = pit["compound"] or ("hard" if tyres.compound != "hard" else "medium")
            stops.append(
                {
                    "lap": lap,
                    "from": tyres.compound,
                    "to": new,
                    "wear_in": round(tyres.wear, 3),
                    "at_s": round(elapsed, 2),
                }
            )
            tyres.change(new)
            pit["status"], pit["served_box"] = "lane", True
            pit["stops"] += 1
    elif pit["status"] == "lane" and distance >= lane.length_m - 0.3:
        pit.update(status="none", requested=False, compound=None, served_box=False)


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    array = np.asarray(values)
    return {
        "p50": round(float(np.percentile(array, 50)), 2),
        "p99": round(float(np.percentile(array, 99)), 2),
        "max": round(float(array.max()), 2),
    }
