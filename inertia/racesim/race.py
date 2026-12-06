"""Solo race on the organizers' practice physics, with tyres, pit stops, sporting rules and race timing.

Opponents and everything that needs them (radar, slipstream, dirty air, car contact, the grid)
live on the race-bots branch. What is modelled, and how closely (see docs/RACESIM.md):
  * Physics: f1tenth single-track model and the organizers' runoff surfaces (`simulation.grand_prix`).
  * Camera: `RaceCamera` (NumPy) or `GodotCamera` (Godot 4), the server-style 320×240 view.
  * Tyres: wear per metre (more in corners) and grip from the compound specs in `race_info`.
  * Pit stops, as the server runs them (`pit.py`): inside the pit window a request starts at the
    approach station; the driver steers at a 2.17 m/s cap, then the server drives the car into the
    lane, stops it 2 s for fresh tyres and merges it back.
  * Latency: every drive() call is timed; up to two isolated late replies are tolerated in a race.
  * Stalling: 20 s below 0.25 m/s outside server-driven pit phases retires the car.
  * Strikes: track-limit excursions and wall hits; `max_strikes` (5) means a black flag.
  * Sporting penalties: the third track-limit excursion adds time to the race classification.
  * Qualifying: optional solo timed laps before the race, where a breach invalidates the lap.
"""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, TypedDict

import gymnasium as gym
import numpy as np
from simulation.grand_prix.policy import (
    Action,
    CarState,
    FrameHistory,
    Observation,
    OpponentReading,
    RaceSituation,
)
from simulation.grand_prix.runoff import wheel_track_excesses

from inertia.racesim.camera import CAR_COLOURS, Look, RaceCamera
from inertia.racesim.godot_camera import GodotCamera
from inertia.racesim.pit import (
    APPROACH_M,
    APPROACH_SPEED_MPS,
    EXIT_SPEED_MPS,
    PHASES,
    SERVER_PHASES,
    lane_blend,
    pit_lane,
)
from inertia.racesim.track import RaceTrack
from inertia.strategy.tyre_strategy import DEFAULT_COMPOUND_SPECS, _grip_at_wear

# Tyre wear per metre: the template's base rate (0.0005/m under 8 laps, else 0.00022/m) times a
# lateral-load factor fitted to the dataset's race_traffic_tyrewear shards (mean ~1.39, template 1.35).
WEAR_PER_M_SHORT, WEAR_PER_M_LONG, SHORT_RACE_LAPS = 0.0005, 0.00022, 8
WEAR_LATERAL_BASE, WEAR_LATERAL_LOAD = 1.337, 0.238
MAX_STOPS = 2  # SUBMISSION.md: one or two stops are permitted
PHYSICS_DT, CONTROL_HZ = 0.01, 20.0
WALL_CLEARANCE_M = 0.2  # a car that hits the wall is put back this far inside the road edge (assumption)
WALL_GAP_S = 1.0  # touching the wall again within this is the same incident
QUALIFYING_DEADLINE_MS = 100.0


@dataclass
class RaceConfig:
    track: str = "Spielberg"
    laps: int = 10
    seed: int = 0
    track_degradation: float = 1.0
    track_abrasion: float = 1.0
    pit_window: tuple[int, int] = (2, 9)
    deadline_ms: float = 0.0  # 0 = off (local CPU != H100)
    warn_ms: float = 25.0  # the organizers' advice: keep every step under this
    max_strikes: int = 5  # track limits plus wall hits; reaching it is a black flag
    cutoff_s: float | None = None
    random_look: bool = True
    renderer: str = "numpy"  # "numpy" (fast approximation) or "godot" (the server's engine)
    wear_scale: float = 1.0  # multiplies wear; >1 shortens a test race's tyre life
    qualifying_laps: int = 0  # 0 = no qualifying session
    qualifying_deadline_ms: float = QUALIFYING_DEADLINE_MS
    track_limit_penalty_threshold: int = 3  # 0 = off
    track_limit_penalty_s: float = 5.0  # local approximation; organizers do not publish an amount
    max_isolated_late_replies: int = 2
    stall_speed_mps: float = 0.25
    stall_timeout_s: float = 20.0


class _TimedLap(TypedDict):
    time_s: float
    valid: bool


class _LateReply(TypedDict):
    tick: int
    time_s: float
    elapsed_ms: float
    limit_ms: float


class _Penalty(TypedDict):
    tick: int
    time_s: float
    reason: str
    penalty_s: float


@dataclass
class _QualifyingLaps:
    started_at: float = 0.0
    breached: bool = False
    laps: list[_TimedLap] = field(default_factory=list)

    def advance(self, travelled: float, length: float, outside: bool, now: float) -> None:
        self.breached |= outside
        if travelled >= (len(self.laps) + 1) * length:
            self.laps.append({"time_s": round(now - self.started_at, 3), "valid": not self.breached})
            self.started_at = now
            self.breached = outside

    @property
    def best_time(self) -> float | None:
        return min((lap["time_s"] for lap in self.laps if lap["valid"]), default=None)


@dataclass
class Car:
    index: int
    colour: tuple[int, int, int]
    compound: str
    travelled: float = 0.0
    station: float = 0.0
    segment: int | None = None
    wear: float = 0.0
    tyre_age_m: float = 0.0
    damage: float = 0.0
    strikes: int = 0
    wall_strikes: int = 0
    last_wall_hit: float = -math.inf
    off_track: bool = False
    lateral: float = 0.0
    compounds_used: list[str] = field(default_factory=list)
    pit_requested: bool = False
    pit_compound: str | None = None
    pit_status: str = "not_required"  # then approach, entering, serving, exiting, merging, complete
    pit_progress: float = 0.0  # along the lane from where the server takes over
    pit_lateral: float = 0.0
    serve_until: float = 0.0
    stops: int = 0
    finished_at: float | None = None
    retired: str | None = None
    control: tuple[float, float] = (0.0, 0.0)
    act: Callable[[Observation], Any] | None = None
    history: FrameHistory = field(default_factory=FrameHistory)
    latencies: list[float] = field(default_factory=list)
    late_replies: int = 0
    consecutive_late_replies: int = 0
    late_reply_events: list[_LateReply] = field(default_factory=list)
    qualifying: _QualifyingLaps | None = None
    penalty_s: float = 0.0
    penalties: list[_Penalty] = field(default_factory=list)

    def lap(self, length: float) -> int:
        return max(1, int(math.floor(self.travelled / length)) + 1)


def race_info(config: RaceConfig, track: RaceTrack, *, qualifying: bool = False) -> dict[str, Any]:
    info = {
        "track_length_m": track.length_m,
        "total_laps": config.laps,
        "track_degradation": config.track_degradation,
        "track_abrasion": config.track_abrasion,
        "available_compounds": ["soft", "medium", "hard"],
        "compounds": DEFAULT_COMPOUND_SPECS,
        "mandatory_pit": not qualifying,
        "mandatory_two_compounds": not qualifying,
    }
    if not qualifying:
        info.update(pit_window_start_lap=config.pit_window[0], pit_window_end_lap=config.pit_window[1])
    return info


def _act(car: Car, observation: Observation) -> Action:
    assert car.act is not None
    started = time.perf_counter()
    action = car.act(observation)
    car.latencies.append((time.perf_counter() - started) * 1000)
    if not isinstance(action, Action):
        raise TypeError(f"drive() must return the runner's Action (simulation.grand_prix.policy), got {type(action)}")
    return action


def _apply(car: Car, action: Action, config: RaceConfig, tick: int, now: float) -> None:
    if config.deadline_ms and car.latencies[-1] > config.deadline_ms:
        car.late_replies += 1
        car.consecutive_late_replies += 1
        car.late_reply_events.append(
            {"tick": tick, "time_s": now, "elapsed_ms": car.latencies[-1], "limit_ms": config.deadline_ms}
        )
        if car.qualifying is not None:
            _retire(car, "deadline", config)
        elif car.consecutive_late_replies >= 2 or car.late_replies > config.max_isolated_late_replies:
            _retire(car, "timeout", config)
        return
    car.consecutive_late_replies = 0
    car.control = (action.steering_rad, min(action.target_speed_mps, 8.0))
    if action.pit_request and car.qualifying is None:  # a request stays queued until the stop is served
        car.pit_requested = True
        car.pit_compound = action.pit_compound or car.pit_compound or car.compound


def run_race(
    driver: Any,
    config: RaceConfig,
    *,
    qualifying_driver_factory: Callable[[], Any] | None = None,
    on_frame: Callable[[int, np.ndarray, Observation, Action], None] | None = None,
    on_tick: Callable[[int, "Car", np.ndarray], None] | None = None,
) -> dict[str, Any]:
    """Race `driver` (an object with `drive`, optional `choose_starting_tyre`) alone on the circuit.

    With qualifying enabled, supply `qualifying_driver_factory` to give the car a fresh policy for qualifying.
    `on_tick(tick, car, pose)` sees our car's pose every control tick (e.g. to film it from a chase camera).
    """
    rng = np.random.default_rng(config.seed)
    track = RaceTrack.load(config.track)
    look = Look.sample(rng, "dataset") if config.random_look else Look.dataset()
    qualifying = None
    if config.qualifying_laps:
        quali_config = replace(config, laps=config.qualifying_laps, deadline_ms=config.qualifying_deadline_ms)
        policy = qualifying_driver_factory() if qualifying_driver_factory is not None else driver
        solo = _make_car(policy, race_info(quali_config, track, qualifying=True))
        solo.qualifying = _QualifyingLaps()
        _run_session(solo, quali_config, track, look)
        qualifying = {
            "laps": solo.qualifying.laps,
            "best_lap_s": solo.qualifying.best_time,
            "retired": solo.retired,
            "missed_deadlines": solo.late_replies,
            "latency_ms": _latency(solo.latencies),
        }
    car = _make_car(driver, race_info(config, track))
    car.travelled = -0.5  # start just behind the line
    t = _run_session(car, config, track, look, on_frame=on_frame, on_tick=on_tick)
    result = _results(car, track.length_m, config, t)
    if qualifying is not None:
        result["qualifying"] = qualifying
    return result


def _make_car(policy: Any, info: dict[str, Any]) -> Car:
    choose = getattr(policy, "choose_starting_tyre", None)
    car = Car(0, CAR_COLOURS[0], choose(dict(info)) if callable(choose) else "medium")
    car.act = getattr(policy, "drive", policy)
    car.compounds_used.append(car.compound)
    return car


def _run_session(car: Car, config: RaceConfig, track: RaceTrack, look: Look, *, on_frame=None, on_tick=None) -> float:
    g, length = track.geometry, track.length_m
    camera: RaceCamera | GodotCamera = (
        GodotCamera(track, seed=config.seed)
        if config.renderer == "godot"
        else RaceCamera(track, look, seed=config.seed)
    )
    env = gym.make(
        "f1tenth_gym:f1tenth-v0",
        config={
            "map": track.assets.track,
            "seed": config.seed,
            "num_agents": 1,
            "timestep": PHYSICS_DT,
            "model": "st",
            "integrator": "rk4",
            "control_input": ["speed", "steering_angle"],
            "observation_config": {"type": "original"},
        },
    )
    track.runoff.install(env)
    _keep_heading_on_wall_hits(env)
    agent = env.unwrapped.sim.agents[0]  # type: ignore[attr-defined]
    base_params = dict(agent.params)
    interval = round(1 / (PHYSICS_DT * CONTROL_HZ))
    cutoff = config.cutoff_s or config.laps * length / 2.0 + 60
    t = 0.0
    low_speed_steps = 0
    try:
        state, _ = env.reset(seed=config.seed, options={"poses": np.array([g.point_at(car.travelled, 0.0)])})
        car.station = g.project(*_pose(state)[:2]).s_m
        for step in range(int(cutoff / PHYSICS_DT)):
            t = step * PHYSICS_DT
            pose, speed = _pose(state), float(state["linear_vels_x"][0])
            if step % interval == 0:
                tick = step // interval
                frame = camera.render(float(pose[0]), float(pose[1]), float(pose[2]))
                observation = _observation(frame, tick, car, speed, config, track)
                if on_tick is not None:
                    on_tick(tick, car, pose)
                action = _act(car, observation)
                _apply(car, action, config, tick, t)
                if on_frame is not None:
                    on_frame(tick, frame, observation, action)
            steer, target = car.control
            if car.pit_status == "approach":
                target = min(target, APPROACH_SPEED_MPS)
            server_driven = car.pit_status in SERVER_PHASES
            if server_driven or car.retired:
                steer, target = 0.0, 0.0
            if car.retired:
                agent.state[[2, 3, 5, 6]] = 0.0
            grip = _grip_at_wear(DEFAULT_COMPOUND_SPECS[car.compound], car.wear) * (1 - 0.3 * car.damage)
            agent.params = dict(base_params, mu=base_params["mu"] * grip)
            if server_driven and not car.retired:
                _pit_lane(car, agent, track, t, PHYSICS_DT)
            state, _, _, _, _ = env.step(np.array([[steer, target]]))
            now = (step + 1) * PHYSICS_DT
            _advance(car, _pose(state), agent, track, config, now)
            if car.retired is None and car.finished_at is None and car.travelled >= config.laps * length:
                car.finished_at = now
            if car.finished_at is not None or car.retired:
                break
            if car.qualifying is None:
                if server_driven or car.pit_status in SERVER_PHASES or abs(agent.state[3]) >= config.stall_speed_mps:
                    low_speed_steps = 0
                else:
                    low_speed_steps += 1
                    if low_speed_steps * PHYSICS_DT >= config.stall_timeout_s:
                        _retire(car, "stalled", config)
                        return now
    finally:
        env.close()
        if isinstance(camera, GodotCamera):
            camera.close()
    return t


def _pose(state) -> np.ndarray:
    return np.array([float(np.asarray(state[k])[0]) for k in ("poses_x", "poses_y", "poses_theta")])


def _observation(frame, tick, me: Car, speed: float, config: RaceConfig, track: RaceTrack) -> Observation:
    length = track.length_m
    lap = min(me.lap(length), config.laps)
    grip = _grip_at_wear(DEFAULT_COMPOUND_SPECS[me.compound], me.wear)
    situation = RaceSituation(
        position=1,
        lap=lap,
        total_laps=config.laps,
        gap_ahead_m=None,
        gap_behind_m=None,
        grip_fraction=float(grip),
        pit_window_open=me.qualifying is None and config.pit_window[0] <= lap <= config.pit_window[1],
        pit_status=me.pit_status,
        pit_requested=me.pit_requested,
        mandatory_stop_served=me.stops > 0,
        tyre_compound=me.compound,
        tyre_age_laps=me.tyre_age_m / length,
        compounds_used=tuple(dict.fromkeys(me.compounds_used)),
        track_degradation=config.track_degradation,
        track_abrasion=config.track_abrasion,
        pit_compound_requested=me.pit_compound if me.pit_requested else None,
        two_compound_satisfied=len(set(me.compounds_used)) >= 2,
    )
    return Observation(
        frame,
        speed,
        tick,
        "qualifying" if me.qualifying is not None else "race",
        float(min(1.0, me.wear)),
        situation=situation,
        opponents=(OpponentReading(),) * 4,
        car_state=CarState(float(me.damage), float(min(1.0, me.wear)), me.strikes - me.wall_strikes, me.compound),
        previous_frame=me.history.advance(frame, tick),
    )


def _retire(car: Car, reason: str, config: RaceConfig) -> None:
    if car.retired is None:
        car.retired = reason
        car.control = (0.0, 0.0)


def _strike(car: Car, config: RaceConfig) -> None:
    car.strikes += 1
    if config.max_strikes and car.strikes >= config.max_strikes:
        _retire(car, "black_flag", config)


def _track_limit_strike(car: Car, config: RaceConfig, now: float) -> None:
    _strike(car, config)
    if config.track_limit_penalty_threshold == car.strikes - car.wall_strikes:
        car.penalty_s = config.track_limit_penalty_s
        car.penalties.append(
            {
                "tick": math.floor(round(now * CONTROL_HZ, 9)),
                "time_s": now,
                "reason": "track_limits",
                "penalty_s": config.track_limit_penalty_s,
            }
        )


def _pit_lane(car: Car, agent, track: RaceTrack, now: float, dt: float) -> None:
    """The server's part of the stop, on rails: entering, serving, exiting and merging."""
    g, state, lane = track.geometry, agent.state, pit_lane(track)
    speed = 0.0
    if car.pit_status == "serving":
        if now >= car.serve_until:
            car.compound = car.pit_compound or car.compound
            car.compounds_used.append(car.compound)
            car.wear = 0.0
            car.tyre_age_m = 0.0
            car.stops += 1
            car.pit_requested = False
            car.pit_status = "exiting"
    else:
        _, distance, duration = next(phase for phase in PHASES if phase[0] == car.pit_status)
        speed = distance / duration
        car.pit_progress += speed * dt
        car.travelled += speed * dt
        exiting_end = lane.box_m + PHASES[2][1]
        if car.pit_status == "entering" and car.pit_progress >= lane.box_m:
            car.pit_status, car.serve_until, speed = "serving", now + PHASES[1][2], 0.0
        elif car.pit_status == "exiting" and car.pit_progress >= exiting_end:
            car.pit_status = "merging"
        elif car.pit_status == "merging" and car.pit_progress >= lane.length_m:
            car.pit_status, speed = "complete", EXIT_SPEED_MPS
    blend = lane_blend(lane, car.pit_progress)
    start = car.pit_lateral if car.pit_progress < lane.box_m else 0.0
    x, y, yaw = g.point_at(
        (lane.entry_s + car.pit_progress) % track.length_m, start * (1 - blend) + lane.lateral_m * blend
    )
    state[0], state[1], state[4] = x, y, yaw
    state[2] = state[5] = state[6] = 0.0
    state[3] = speed


def _advance(car: Car, pose: np.ndarray, agent, track: RaceTrack, config: RaceConfig, now: float) -> None:
    if car.retired is not None or car.finished_at is not None:
        return
    g, length = track.geometry, track.length_m
    projection = g.project(pose[0], pose[1], car.segment)
    car.segment = projection.segment_index
    delta = (projection.s_m - car.station + length / 2) % length - length / 2
    car.station = projection.s_m
    car.lateral = projection.lateral_m
    if car.pit_status in SERVER_PHASES:
        return
    before = car.travelled
    car.travelled += delta
    if delta > 0:
        k = abs(track.curvature[track.profile_index(car.station)]) * float(agent.state[3]) ** 2
        load = WEAR_LATERAL_BASE + WEAR_LATERAL_LOAD * min(1.0, k / 4.0)
        per_m = WEAR_PER_M_SHORT if config.laps < SHORT_RACE_LAPS else WEAR_PER_M_LONG
        rate = DEFAULT_COMPOUND_SPECS[car.compound]["wear_rate"] * config.track_degradation * config.wear_scale
        car.wear = min(1.0, car.wear + delta * per_m * load * rate)
        car.tyre_age_m += delta
    excess = max(
        wheel_track_excesses(
            pose[0], pose[1], pose[2], lambda x, y: _sl(g, x, y, car.segment), g.width_at, agent.params
        )
    )
    outside = excess > 1e-12
    if car.qualifying is not None:
        car.qualifying.advance(car.travelled, length, outside, now)
        if outside and not car.off_track:
            car.strikes += 1
        car.off_track = outside
        agent.in_collision = False
        return
    if outside and not car.off_track:
        _track_limit_strike(car, config, now)
    car.off_track = outside
    lane = pit_lane(track)

    def crossed(station: float) -> bool:
        return math.floor((car.travelled - station) / length) > math.floor((before - station) / length)

    if car.pit_status == "approach" and crossed(lane.entry_s):
        car.pit_status, car.pit_progress, car.pit_lateral = "entering", 0.0, car.lateral
        return
    lap = max(1, int((car.travelled + APPROACH_M + lane.box_m) // length) + 1)  # the lap the car stops on
    window = config.pit_window[0] <= lap <= config.pit_window[1]
    finishing = car.travelled + APPROACH_M + lane.length_m >= config.laps * length
    if (
        crossed(lane.approach_s)
        and car.pit_status in ("not_required", "complete")
        and car.retired is None
        and car.travelled > 0
        and car.pit_requested
        and window
        and car.stops < MAX_STOPS
        and not finishing
    ):
        car.pit_status = "approach"
    if car.retired is None and bool(getattr(agent, "in_collision", False)):
        agent.in_collision = False
        if now - car.last_wall_hit > WALL_GAP_S:
            car.damage = min(1.0, car.damage + 0.2)
            car.wall_strikes += 1
            _strike(car, config)
            if car.damage >= 1.0:
                _retire(car, "damage", config)
        car.last_wall_hit = now
        # Back off the wall onto the road edge, or f1tenth's wall check keeps stopping the car there.
        right, left = (float(w) for w in g.width_at(car.station))
        lateral = min(max(car.lateral, WALL_CLEARANCE_M - right), left - WALL_CLEARANCE_M)
        agent.state[0], agent.state[1], _ = g.point_at(car.station, lateral)


def _keep_heading_on_wall_hits(env) -> None:
    """f1tenth stops a car at the wall by zeroing its state from index 3 on, heading included, which
    turns the car to face +x and sends it round the circuit backwards. Keep the heading; it still stops."""
    for agent in env.unwrapped.sim.agents:
        check = agent.check_ttc

        def check_keeping_heading(scan, agent=agent, check=check):
            yaw = float(agent.state[4])
            hit = check(scan)
            agent.state[4] = yaw
            return hit

        agent.check_ttc = check_keeping_heading


def _sl(g, x: float, y: float, segment: int) -> tuple[float, float]:
    # Wheels are projected near the car's own segment (±3 m), so a wheel on another part of the
    # circuit where the roads overlap (Suzuka's crossover, Norisring's hairpin) still counts as off.
    p = g.project(x, y, segment, window=8)
    return p.s_m, p.lateral_m


def _latency(values: list[float]) -> dict[str, float]:
    lat = np.asarray(values) if values else np.zeros(1)
    return {key: round(float(np.percentile(lat, q)), 2) for key, q in (("p50", 50), ("p99", 99), ("max", 100))}


def _results(me: Car, length: float, config: RaceConfig, t: float) -> dict[str, Any]:
    return {
        "track": config.track,
        "laps": config.laps,
        "finished": me.finished_at is not None,
        "race_time_s": round(me.finished_at, 2) if me.finished_at else None,
        "penalty_s": me.penalty_s,
        "penalties": me.penalties,
        "adjusted_race_time_s": round(me.finished_at + me.penalty_s, 2) if me.finished_at is not None else None,
        "sim_time_s": round(t, 2),
        "laps_completed": round(max(0.0, me.travelled) / length, 2),
        "stops": me.stops,
        "compounds_used": list(dict.fromkeys(me.compounds_used)),
        "scores": me.finished_at is not None and me.stops >= 1 and len(set(me.compounds_used)) >= 2,
        "damage": round(me.damage, 3),
        "strikes": me.strikes,
        "track_limit_strikes": me.strikes - me.wall_strikes,
        "wall_strikes": me.wall_strikes,
        "retired": me.retired,
        "retired_reason": me.retired,
        "final_tyre_wear": round(float(me.wear), 3),
        "latency_ms": _latency(me.latencies),
        "steps_over_warn_ms": sum(v > config.warn_ms for v in me.latencies),
        "steps_over_50ms": sum(v > 50.0 for v in me.latencies),
        "missed_deadlines": me.late_replies,
        "late_replies": me.late_replies,
        "late_reply_events": me.late_reply_events,
    }
