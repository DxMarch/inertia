"""Multi-car race on the public simulator's physics, with tyres, pit stops, radar and race timing.

What is modelled, and how closely (see docs/RACESIM.md):
  * Start: staggered standing grid, red lights and a reaction delay for scripted cars.
  * Opponents: noisy scripted cars, or copies of any driver racing with their own cameras.
  * Physics: f1tenth single-track model and the organizers' runoff surfaces (`simulation.grand_prix`).
  * Camera: `RaceCamera` (NumPy) or `GodotCamera` (Godot 4), the server-style 320×240 view with opponents drawn in.
  * Tyres: wear per metre (more in corners) and grip from the compound specs in `race_info`.
  * Pit stops, as the server runs them (`pit.py`): inside the pit window a request starts at the
    approach station; the driver steers at a 2.17 m/s cap, then the server drives the car into the
    lane, stops it 2 s for fresh tyres and merges it back.
  * Slipstream and dirty air from the time gap to the car ahead.
  * Contact: as on the server, touching cars keep their motion and pass through each other; each
    incident adds damage scaled by the impact speed, and retired cars are removed from traffic.
  * Latency: every drive() call is timed; up to two isolated late replies are tolerated in a race.
  * Stalling: 20 s below 0.25 m/s outside server-driven pit phases retires the car.
  * Strikes: five combined track-limit and wall strikes or three at-fault contacts black-flag a car.
    (black flag), as in the GP1 judged report.
  * Sporting penalties: 5 s per at-fault contact and 5 s at the third track-limit excursion.
"""

import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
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

from inertia.racesim.camera import CAR_COLOURS, CarPose, Look, RaceCamera
from inertia.racesim.expert import BOT_SKILL, Expert, Traffic, with_noise
from inertia.racesim.godot_camera import GodotCamera
from inertia.racesim.pit import (
    APPROACH_M,
    APPROACH_SPEED_MPS,
    EXIT_SPEED_MPS,
    PHASES,
    SERVER_PHASES,
    lane_pose,
    pit_lane,
)
from inertia.racesim.track import RaceTrack
from inertia.strategy.tyre_strategy import DEFAULT_COMPOUND_SPECS, _grip_at_wear, choose_pit_compound

# Tyre wear per metre: the template's base rate (0.0005/m under 8 laps, else 0.00022/m) times a
# lateral-load factor fitted to the dataset's race_traffic_tyrewear shards (mean ~1.39, template 1.35).
WEAR_PER_M_SHORT, WEAR_PER_M_LONG, SHORT_RACE_LAPS = 0.0005, 0.00022, 8
WEAR_LATERAL_BASE, WEAR_LATERAL_LOAD = 1.337, 0.238
WALL_GAP_S = 1.0
WALL_CLEARANCE_M = 0.2  # a car that hits the wall is put back this far inside the road edge (assumption)
# GP4 race telemetry: a 2.19 m/s wheel-to-wheel hit added 0.046% wheel damage and changed neither car's motion
NEAR_TRAFFIC_M = 3.0  # bots judge cars this close by where they are, not by track position
CONTACT_DAMAGE_PER_MPS = 0.000213  # damage per m/s of closing speed, once per incident
CAR_LENGTH_M = 0.58  # f1tenth body length
FOLLOW_HEADWAY_S = 0.35  # scripted cars keep this time gap (plus 0.25 m) to a car directly ahead
WAKE_WIDTH_M = 0.31  # a car ahead tows or disturbs only within one car width of our line
MAX_SPEED_MPS = 8.0  # the server's cap on target speed
MAX_STOPS = 2  # SUBMISSION.md: one or two stops are permitted
PHYSICS_DT, CONTROL_HZ = 0.01, 20.0
QUALIFYING_DEADLINE_MS = 100.0


@dataclass
class RaceConfig:
    track: str = "Spielberg"
    laps: int = 10
    opponents: int = 6  # the server races 6 opponents
    grid_slot: int = 3  # 0 = pole
    seed: int = 0
    track_degradation: float = 1.0
    track_abrasion: float = 1.0
    pit_window: tuple[int, int] = (2, 9)
    deadline_ms: float = 0.0  # 0 = off (local CPU != H100)
    warn_ms: float = 25.0  # the organizers' advice: keep every step under this
    max_strikes: int = 5  # combined track limits and wall hits
    contact_penalty_s: float = 5.0
    keep_retired: bool = False  # legacy option; retired cars are always removed from traffic
    cutoff_s: float | None = None
    random_look: bool = True
    spectate: bool = False  # keep racing the other cars after ours finishes or retires (for clips)
    renderer: str = "numpy"  # "numpy" (fast approximation) or "godot" (the server's engine)
    wear_scale: float = 1.0  # multiplies wear; >1 shortens a test race's tyre life
    opponent_noise: bool = True
    parallel_drivers: bool = True  # call every policy car's drive() at once, as on a shared race machine
    qualifying_laps: int = 0  # 0 = use the manual grid
    qualifying_deadline_ms: float = QUALIFYING_DEADLINE_MS
    track_limit_penalty_threshold: int = 3  # 0 = off
    track_limit_penalty_s: float = 5.0  # local approximation; organizers do not publish an amount
    max_isolated_late_replies: int = 2
    stall_speed_mps: float = 0.25
    stall_timeout_s: float = 20.0
    max_contact_strikes: int = 3
    contact_repeat_window_s: float = 5.0
    contact_grace_s: float = 5.0
    start_light_count: int = 5  # 0 skips the countdown
    start_light_interval_s: float = 1.0
    start_hold_s: tuple[float, float] = (0.5, 1.5)
    opponent_reaction_s: tuple[float, float] = (0.15, 0.35)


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


class _Contact(_Penalty):
    other_car: int
    at_fault: bool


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
    expert: Expert | None = None  # None = the policy under test
    travelled: float = 0.0
    station: float = 0.0
    segment: int | None = None
    wear: float = 0.0
    tyre_age_m: float = 0.0
    damage: float = 0.0
    strikes: int = 0
    wall_strikes: int = 0
    contact_strikes: int = 0
    cleared: bool = False  # retired and removed from the track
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
    last_counted_contact: dict[int, float] = field(default_factory=dict)  # stored on the lower-index car of each pair
    touching: set[int] = field(default_factory=set)  # cars overlapping this one now (lower-index car of each pair)
    contacts: list[_Contact] = field(default_factory=list)
    last_wall_hit: float = -math.inf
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
    start_delay_ticks: int = 0

    def lap(self, length: float) -> int:
        return max(1, int(math.floor(self.travelled / length)) + 1)


def race_info(config: RaceConfig, track: RaceTrack, *, qualifying: bool = False) -> dict[str, Any]:
    return {
        "track_length_m": track.length_m,
        "total_laps": config.laps,
        "track_degradation": config.track_degradation,
        "track_abrasion": config.track_abrasion,
        "available_compounds": ["soft", "medium", "hard"],
        "compounds": DEFAULT_COMPOUND_SPECS,
        "pit_window_start_lap": config.pit_window[0],
        "pit_window_end_lap": config.pit_window[1],
        "mandatory_pit": not qualifying,
        "mandatory_two_compounds": not qualifying,
    }


def _radar(ego: int, poses: np.ndarray, speeds: np.ndarray, cars: list[Car], length: float):
    ex, ey, eyaw = poses[ego]
    c, s = math.cos(eyaw), math.sin(eyaw)
    readings = []
    for j, car in enumerate(cars):
        if j == ego or not _on_track(car):
            continue
        dx, dy = poses[j, 0] - ex, poses[j, 1] - ey
        rng = math.hypot(dx, dy)
        rel_yaw = (poses[j, 2] - eyaw + math.pi) % (2 * math.pi) - math.pi
        lon, lat = c * dx + s * dy, -s * dx + c * dy
        rvx = speeds[j] * math.cos(poses[j, 2]) - speeds[ego] * c
        rvy = speeds[j] * math.sin(poses[j, 2]) - speeds[ego] * s
        closing = -(dx * rvx + dy * rvy) / max(rng, 1e-6)
        gap = (cars[j].travelled - cars[ego].travelled + length / 2) % length - length / 2
        track_closing = (
            speeds[ego] - speeds[j] * math.cos(rel_yaw) if gap > 0 else speeds[j] * math.cos(rel_yaw) - speeds[ego]
        )
        readings.append(
            OpponentReading(True, rng, lon, lat, int(np.sign(lat)), gap, closing, track_closing, rel_yaw, 0.58, 0.31)
        )
    readings.sort(key=lambda r: r.range_m)
    return tuple(readings[:4]) + (OpponentReading(),) * (4 - min(4, len(readings)))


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
        if tick < 0:  # standing-start countdown; drop the action without a race miss
            return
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
    opponent_factory: Callable[[], Any] | None = None,
    qualifying_driver_factory: Callable[[], Any] | None = None,
    on_frame: Callable[[int, np.ndarray, Observation, Action], None] | None = None,
    on_tick: Callable[[int, list["Car"], np.ndarray], None] | None = None,
    on_start_lights: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Race `driver` (an object with `drive`, optional `choose_starting_tyre`) against opponents.

    Opponents are noisy map-aware `Expert`s, or drivers made by `opponent_factory` (each gets its own camera).
    With qualifying enabled, supply `qualifying_driver_factory` to give the ego car a fresh policy for qualifying.
    `on_start_lights` reports the lit count before the corresponding frame, including zero at lights out.
    """
    rng = np.random.default_rng(config.seed)
    track = RaceTrack.load(config.track)
    look = Look.sample(rng, "dataset") if config.random_look else Look.dataset()
    info = race_info(config, track)
    n = config.opponents + 1
    ego = max(0, min(config.grid_slot, n - 1))
    cars: list[Car] = []
    qualifying: list[dict[str, Any]] = []
    quali_config = replace(config, laps=config.qualifying_laps, deadline_ms=config.qualifying_deadline_ms)
    quali_info = race_info(quali_config, track, qualifying=True)
    opponent = 0
    for i in range(n):
        policy = driver if i == ego else (opponent_factory() if opponent_factory is not None else None)
        colour = CAR_COLOURS[0] if i == ego else CAR_COLOURS[(opponent + 1) % len(CAR_COLOURS)]
        expert = None
        if policy is not None:
            compound = "medium"
        else:
            skill = with_noise(BOT_SKILL, config.opponent_noise)
            expert = Expert(track, skill, seed=config.seed * 100 + i)
            compound = ("medium", "hard", "soft")[opponent % 3]
        if config.qualifying_laps:
            if i == ego:
                solo_policy = qualifying_driver_factory() if qualifying_driver_factory is not None else driver
            else:
                solo_policy = opponent_factory() if opponent_factory is not None else None
            solo = _make_car(0, colour, compound, solo_policy, quali_info)
            if expert is not None:
                solo.expert = Expert(track, skill, seed=config.seed * 100 + i)
            solo.qualifying = _QualifyingLaps()
            _run_session([solo], 0, quali_config, track, look)
            qualifying.append(
                {
                    "you": i == ego,
                    "laps": solo.qualifying.laps,
                    "best_lap_s": solo.qualifying.best_time,
                    "retired": solo.retired,
                    "missed_deadlines": solo.late_replies,
                    "latency_ms": _latency(solo.latencies),
                }
            )
        car = _make_car(i, colour, compound, policy, info)
        car.expert = expert
        if i != ego:
            opponent += 1
        cars.append(car)
    if qualifying:
        grid = sorted(
            range(n), key=lambda i: qualifying[i]["best_lap_s"] if qualifying[i]["best_lap_s"] is not None else math.inf
        )
        cars = [cars[i] for i in grid]
        qualifying = [qualifying[i] for i in grid]
        ego = grid.index(ego)
    for i, car in enumerate(cars):
        car.index = i
        row, side = divmod(i, 2)
        car.travelled = -0.75 - 1.6 * row - 0.1 * side
        car.lateral = 0.4 if side == 0 else -0.4
    t = _run_session(
        cars, ego, config, track, look, on_frame=on_frame, on_tick=on_tick, on_start_lights=on_start_lights
    )
    result = _results(cars, ego, track.length_m, config, t)
    if qualifying:
        result["qualifying"] = [{"grid_position": i, **row} for i, row in enumerate(qualifying, 1)]
    return result


def _make_car(index: int, colour: tuple[int, int, int], compound: str, policy: Any, info: dict[str, Any]) -> Car:
    choose = getattr(policy, "choose_starting_tyre", None)
    car = Car(index, colour, choose(dict(info)) if callable(choose) else compound)
    if policy is not None:
        car.act = getattr(policy, "drive", policy)
    car.compounds_used.append(car.compound)
    return car


def _run_session(cars, ego, config, track, look, *, on_frame=None, on_tick=None, on_start_lights=None) -> float:
    g, length = track.geometry, track.length_m
    n = len(cars)
    qualifying = cars[ego].qualifying is not None
    lights_out_tick, light_ticks = 0, 1
    if not qualifying:
        start_rng = np.random.default_rng(np.random.SeedSequence([config.seed, 1]))
        light_ticks = max(1, math.ceil(config.start_light_interval_s * CONTROL_HZ))
        hold_ticks = max(1, math.ceil(start_rng.uniform(*config.start_hold_s) * CONTROL_HZ))
        if config.start_light_count:
            lights_out_tick = (config.start_light_count - 1) * light_ticks + hold_ticks
        for car in cars:
            if car.expert is not None:
                car.start_delay_ticks = math.ceil(start_rng.uniform(*config.opponent_reaction_s) * CONTROL_HZ)
    camera: RaceCamera | GodotCamera = (
        GodotCamera(track, seed=config.seed)
        if config.renderer == "godot"
        else RaceCamera(track, look, seed=config.seed)
    )
    poses = np.array([g.point_at(car.travelled, car.lateral) for car in cars])
    env = gym.make(
        "f1tenth_gym:f1tenth-v0",
        config={
            "map": track.assets.track,
            "seed": config.seed,
            "num_agents": n,
            "timestep": PHYSICS_DT,
            "model": "st",
            "integrator": "rk4",
            "control_input": ["speed", "steering_angle"],
            "observation_config": {"type": "original"},
        },
    )
    track.runoff.install(env)
    _keep_heading_on_wall_hits(env)
    agents = env.unwrapped.sim.agents  # type: ignore[attr-defined]
    base_params = [dict(a.params) for a in agents]
    interval = round(1 / (PHYSICS_DT * CONTROL_HZ))
    cutoff = config.cutoff_s or config.laps * length / 2.0 + 60
    policy_cars = [car for car in cars if car.act is not None]
    pool = ThreadPoolExecutor(len(policy_cars)) if config.parallel_drivers and len(policy_cars) > 1 else None
    leader_done: float | None = None
    t = 0.0
    low_speed_steps = [0] * n
    try:
        state, _ = env.reset(seed=config.seed, options={"poses": poses})
        for car in cars:
            car.station = g.project(*poses[car.index, :2]).s_m
        for step in range(-lights_out_tick * interval, int(cutoff / PHYSICS_DT)):
            t = max(0.0, step * PHYSICS_DT)
            poses = np.stack([np.asarray(state[k], float) for k in ("poses_x", "poses_y", "poses_theta")], 1)
            speeds = np.asarray(state["linear_vels_x"], float)
            order = sorted(range(n), key=lambda i: -cars[i].travelled)
            if step % interval == 0:
                race_tick = step // interval
                tick = race_tick + lights_out_tick
                if on_start_lights is not None and race_tick <= 0:
                    on_start_lights(min(config.start_light_count, 1 + tick // light_ticks) if race_tick < 0 else 0)
                for car in cars:
                    if (
                        car.expert is not None
                        and race_tick >= car.start_delay_ticks
                        and car.pit_status not in SERVER_PHASES
                        and not car.retired
                    ):
                        px, py, pyaw = map(float, poses[car.index])
                        lap = car.lap(length)
                        road = track.geometry.point_at(car.station)[2]
                        traffic = [
                            _traffic_view(car, other, poses, float(speeds[other.index]), length, road)
                            for other in cars
                            if other is not car and _on_track(other)
                        ]
                        car.control = car.expert.control(
                            px, py, pyaw, float(speeds[car.index]), car.station, lap, traffic, car.lateral
                        )
                        if not qualifying:
                            box_lap = max(1, int((car.travelled + APPROACH_M + pit_lane(track).box_m) // length) + 1)
                            _bot_pit(car, box_lap, config, length)  # decide for the lap the next box falls on
                active = [car for car in policy_cars if car.retired is None and car.finished_at is None]
                observations = {}
                filming = on_frame is not None and cars[ego] not in active
                for car in [*active, cars[ego]] if filming else active:
                    others = [
                        CarPose(float(poses[c.index, 0]), float(poses[c.index, 1]), float(poses[c.index, 2]), c.colour)
                        for c in cars
                        if c is not car and _on_track(c)
                    ]
                    px, py, pyaw = map(float, poses[car.index])
                    frame = camera.render(px, py, pyaw, others)
                    observations[car.index] = _observation(frame, tick, car, cars, order, speeds, config, track, poses)
                if pool is not None:
                    actions = list(pool.map(_act, active, [observations[car.index] for car in active]))
                else:
                    actions = [_act(car, observations[car.index]) for car in active]
                if on_tick is not None:
                    on_tick(tick, cars, poses)
                for car, action in zip(active, actions, strict=True):
                    _apply(car, action, config, race_tick, race_tick / CONTROL_HZ)
                    if car.index == ego and on_frame is not None:
                        on_frame(tick, observations[ego].frame, observations[ego], action)
                if filming:
                    on_frame(tick, observations[ego].frame, observations[ego], Action(*cars[ego].control))
            if step < 0:
                if cars[ego].retired and not config.spectate:
                    break
                continue
            control = np.zeros((n, 2))
            for car in cars:
                i = car.index
                steer, speed = car.control
                if step < car.start_delay_ticks * interval:
                    continue
                if car.pit_status in SERVER_PHASES or car.retired:
                    steer, speed = 0.0, 0.0
                if car.retired:
                    _park(agents[i].state)
                else:
                    speed = min(MAX_SPEED_MPS, _slipstream(car, cars, speeds, length, speed, steer))
                if car.pit_status == "approach":
                    speed = min(speed, APPROACH_SPEED_MPS)
                grip = _grip_at_wear(DEFAULT_COMPOUND_SPECS[car.compound], car.wear)
                grip *= _dirty_air(car, cars, speeds, length) * (1 - 0.3 * car.damage)
                agents[i].params = dict(base_params[i], mu=base_params[i]["mu"] * grip)
                control[i] = (steer, speed)
            server_driven = {car.index for car in cars if car.pit_status in SERVER_PHASES and not car.retired}
            for car in cars:
                if car.index in server_driven:
                    _pit_lane(car, agents[car.index], track, t, PHYSICS_DT)
            state, _, _, _, _ = env.step(control)
            now = (step + 1) * PHYSICS_DT
            new_poses = np.stack([np.asarray(state[k], float) for k in ("poses_x", "poses_y", "poses_theta")], 1)
            for car in cars:
                i = car.index
                _advance(car, new_poses[i], agents[i], track, config, now)
                if qualifying or car.retired or car.finished_at is not None or car.travelled >= config.laps * length:
                    continue
                if (
                    i in server_driven
                    or car.pit_status in SERVER_PHASES
                    or abs(agents[i].state[3]) >= config.stall_speed_mps
                ):
                    low_speed_steps[i] = 0
                else:
                    low_speed_steps[i] += 1
                    if low_speed_steps[i] * PHYSICS_DT >= config.stall_timeout_s:
                        _retire(car, "stalled", config)
            if not qualifying:
                _contacts(cars, agents, config, now, length)
            for car in cars:
                if car.retired is None and car.finished_at is None and car.travelled >= config.laps * length:
                    car.finished_at = now
                    leader_done = leader_done or car.finished_at
            ego_done = cars[ego].finished_at is not None or cars[ego].retired
            if ego_done:
                unfinished = any(c.retired is None and c.finished_at is None for c in cars)
                settling_penalties = cars[ego].finished_at is not None and any(
                    c.finished_at is not None and c.penalty_s > 0 and now < c.finished_at + c.penalty_s for c in cars
                )
                if qualifying or not (unfinished and (config.spectate or settling_penalties)):
                    if cars[ego].retired == "stalled":
                        t = now
                    break
            if leader_done is not None and t - leader_done > 60:
                break
    finally:
        env.close()
        if pool is not None:
            pool.shutdown()
        if isinstance(camera, GodotCamera):
            camera.close()
    return t


def _observation(frame, tick, me: Car, cars, order, speeds, config, track, poses) -> Observation:
    length = track.length_m
    order = [i for i in order if i == me.index or cars[i].retired is None]
    rank = order.index(me.index)
    ahead = cars[order[rank - 1]].travelled - me.travelled if rank > 0 else None
    behind = me.travelled - cars[order[rank + 1]].travelled if rank + 1 < len(order) else None
    lap = min(me.lap(length), config.laps)
    grip = _grip_at_wear(DEFAULT_COMPOUND_SPECS[me.compound], me.wear) * _dirty_air(me, cars, speeds, length)
    served = me.stops > 0
    situation = RaceSituation(
        position=rank + 1,
        lap=lap,
        total_laps=config.laps,
        gap_ahead_m=ahead,
        gap_behind_m=behind,
        grip_fraction=float(grip),
        pit_window_open=me.qualifying is None and config.pit_window[0] <= lap <= config.pit_window[1],
        pit_status=me.pit_status,
        pit_requested=me.pit_requested,
        mandatory_stop_served=served,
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
        float(speeds[me.index]),
        tick,
        "qualifying" if me.qualifying is not None else "race",
        float(min(1.0, me.wear)),
        situation=situation,
        opponents=_radar(me.index, poses, speeds, cars, length),
        car_state=CarState(float(me.damage), float(min(1.0, me.wear)), me.strikes - me.wall_strikes, me.compound),
        previous_frame=me.history.advance(frame, tick),
    )


def _on_track(car: Car) -> bool:
    return car.retired is None and car.pit_status not in SERVER_PHASES and not car.cleared


def _retire(car: Car, reason: str, config: RaceConfig) -> None:
    if car.retired is None:
        car.retired = reason
        car.cleared = True
        car.control = (0.0, 0.0)


def _strike(car: Car, config: RaceConfig) -> None:
    car.strikes += 1
    if config.max_strikes and car.strikes >= config.max_strikes:
        _retire(car, "black_flag", config)


def _add_penalty(car: Car, now: float, reason: str, penalty_s: float) -> None:
    car.penalty_s += penalty_s
    car.penalties.append(
        {"tick": math.floor(round(now * CONTROL_HZ, 9)), "time_s": now, "reason": reason, "penalty_s": penalty_s}
    )


def _track_limit_strike(car: Car, config: RaceConfig, now: float) -> None:
    _strike(car, config)
    if config.track_limit_penalty_threshold == car.strikes - car.wall_strikes:
        _add_penalty(car, now, "track_limits", config.track_limit_penalty_s)


def _bot_pit(car: Car, lap: int, config: RaceConfig, length: float) -> None:
    """Bots stop once, near their compound's wear cliff or on the last lap of the pit window.

    `lap` is the lap the car reaches the box on if it takes the next pit entry.
    """
    first, last = config.pit_window
    if car.stops or car.pit_requested or not first <= lap <= last:
        return
    cliff = DEFAULT_COMPOUND_SPECS[car.compound]["cliff_wear"]
    if car.wear >= cliff - 0.08 or lap >= last:
        car.pit_requested = True
        car.pit_compound = choose_pit_compound(
            current_compound=car.compound,
            compounds_used=tuple(car.compounds_used),
            remaining_laps=max(1, config.laps - lap),
            track_degradation=config.track_degradation,
            total_laps=config.laps,
            track_length_m=length,
        )


def _pit_lane(car: Car, agent, track: RaceTrack, now: float, dt: float) -> None:
    """The server's part of the stop, on rails: entering, serving, exiting and merging."""
    state, lane = agent.state, pit_lane(track)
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
    x, y, yaw = lane_pose(track, lane, car.pit_progress, car.pit_lateral)
    state[0], state[1], state[4] = x, y, yaw
    state[2] = state[5] = state[6] = 0.0
    state[3] = speed


def _follow(car: Car, target: float, cars: list[Car], speeds: np.ndarray, length: float) -> float:
    """Scripted cars brake for a car directly ahead instead of driving into it; they never pass."""
    for other in cars:
        if other is car or not _on_track(other) or abs(other.lateral - car.lateral) > 0.4:
            continue
        gap = (other.travelled - car.travelled) % length - CAR_LENGTH_M
        own = float(speeds[car.index])
        if 0 <= gap < 0.25 + FOLLOW_HEADWAY_S * own + 1.0:
            ahead = float(speeds[other.index])
            room = max(0.0, gap - 0.25) / (FOLLOW_HEADWAY_S * max(own, 1.0))
            target = min(target, ahead * min(1.0, room) + max(0.0, room - 1.0))
    return target


def _gap_ahead_s(car: Car, cars: list[Car], speeds: np.ndarray, length: float) -> float | None:
    best = None
    for other in cars:
        if other is car or not _on_track(other):
            continue
        gap = (other.travelled - car.travelled) % length - 0.58
        in_wake = abs(other.lateral - car.lateral) < WAKE_WIDTH_M
        if in_wake and 0 < gap < 8 and (best is None or gap < best):
            best = gap
    if best is None:
        return None
    return best / max(float(speeds[car.index]), 0.5)


def _slipstream(car: Car, cars: list[Car], speeds: np.ndarray, length: float, target: float, steer: float) -> float:
    gap = _gap_ahead_s(car, cars, speeds, length)
    if gap is None or gap > 1.0 or abs(steer) > 0.06 or target < speeds[car.index] - 0.05:
        return target
    strength = min(1.0, max(0.0, (gap - 0.30) / 0.30)) if gap < 0.6 else (1.0 - gap) / 0.4
    return target + 0.4 * strength


def _dirty_air(car: Car, cars: list[Car], speeds: np.ndarray, length: float) -> float:
    gap = _gap_ahead_s(car, cars, speeds, length)
    return 1.0 if gap is None or gap > 1.0 else 1.0 - 0.10 * (1.0 - gap)


def _advance(car: Car, pose: np.ndarray, agent, track: RaceTrack, config: RaceConfig, now: float) -> None:
    if car.retired is not None:
        return
    g, length = track.geometry, track.length_m
    projection = g.project(pose[0], pose[1], car.segment)
    car.segment = projection.segment_index
    delta = (projection.s_m - car.station + length / 2) % length - length / 2
    car.station = projection.s_m
    car.lateral = projection.lateral_m
    if car.finished_at is not None:  # still tracked, so traffic and radar see where it really is
        car.travelled += delta
        return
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
        if now - car.last_wall_hit > WALL_GAP_S:  # touching the wall again within it is the same incident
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


def _contact_fault(
    car: Car,
    other: Car,
    speed_a: float,
    speed_b: float,
    c_a: float,
    c_b: float,
    config: RaceConfig,
    now: float,
    length: float,
) -> tuple[Car | None, str]:
    if now < config.contact_grace_s and min(car.lap(length), other.lap(length)) == 1:
        return None, "lap1_grace"
    first, second = (car, other) if car.index < other.index else (other, car)
    if now <= first.last_counted_contact.get(second.index, -math.inf) + config.contact_repeat_window_s:
        return None, "repeat_contact"
    if min(speed_a, speed_b) < config.stall_speed_mps:
        return None, "stopped_car"

    fault = None
    if abs(c_a - c_b) > 0.2:
        if max(c_a, c_b) > 0.0:
            fault = car if c_a > c_b else other
    else:
        gap = (other.travelled - car.travelled + length / 2) % length - length / 2
        if abs(gap) > 0.1:
            fault = car if gap > 0 else other
    if fault is None or fault.finished_at is not None:
        return None, "racing_incident"
    first.last_counted_contact[second.index] = now
    return fault, "at_fault_contact"


def _traffic_view(car: Car, other: Car, poses, speed: float, length: float, heading: float) -> Traffic:
    """Another car as a bot sees it. Close by it is placed along and across the road where the bot
    is (`heading`), since track gaps and offsets bend around a hairpin surveyed as a sharp kink.
    The bot's own yaw is not used: a car changing lane would see its rival move the other way."""
    gap = (other.travelled - car.travelled + length / 2) % length - length / 2
    x, y = float(poses[car.index][0]), float(poses[car.index][1])
    dx, dy = float(poses[other.index][0]) - x, float(poses[other.index][1]) - y
    if math.hypot(dx, dy) < NEAR_TRAFFIC_M:
        along = dx * math.cos(heading) + dy * math.sin(heading)
        across = -dx * math.sin(heading) + dy * math.cos(heading)
        # track order still decides who is ahead, so two cars never both wait for each other
        return Traffic(math.copysign(abs(along), gap), car.lateral + across, speed, other.index)
    return Traffic(gap, other.lateral, speed, other.index)


def _contacts(cars: list[Car], agents, config: RaceConfig, now: float, length: float) -> None:
    """Resolve impacts between on-track cars and judge fault using motion before any impact this tick."""
    bodies = [car for car in cars if _on_track(car)]
    pre_impact = {}
    for car in bodies:
        state = agents[car.index].state
        pre_impact[car.index] = abs(state[3]), _velocity(state)
    for a, car in enumerate(bodies):
        for other in bodies[a + 1 :]:
            if not (_on_track(car) and _on_track(other)):
                continue  # cleared by an earlier impact in this pass
            i, j = car.index, other.index
            me, them = agents[i].state, agents[j].state
            hit = _overlap(me, agents[i].params, them, agents[j].params)
            if hit is None:
                car.touching.discard(j)
                continue
            if j in car.touching:
                continue  # still the same incident: cars pass through each other, as on the server
            car.touching.add(j)
            (nx, ny), depth = hit  # normal from car to other
            v_me, v_them = _velocity(me), _velocity(them)
            closing = float(v_me[0] * nx + v_me[1] * ny) + float(-v_them[0] * nx - v_them[1] * ny)
            wall_reset = now in (car.last_wall_hit, other.last_wall_hit)
            if not wall_reset:
                speed_a, (vx_a, vy_a) = pre_impact[i]
                speed_b, (vx_b, vy_b) = pre_impact[j]
                c_a = float(vx_a * nx + vy_a * ny)
                c_b = float(-vx_b * nx - vy_b * ny)
                fault, reason = _contact_fault(car, other, speed_a, speed_b, c_a, c_b, config, now, length)
            if wall_reset:
                continue  # the overlap was made this step by putting a car back from the wall: nobody's contact
            for c, partner in ((car, other), (other, car)):
                at_fault = c is fault
                c.contacts.append(
                    {
                        "tick": math.floor(round(now * CONTROL_HZ, 9)),
                        "time_s": now,
                        "other_car": partner.index,
                        "at_fault": at_fault,
                        "reason": "hit" if fault is not None and not at_fault else reason,
                        "penalty_s": config.contact_penalty_s if at_fault else 0.0,
                    }
                )
                if c.finished_at is not None:
                    continue
                c.damage = min(1.0, c.damage + CONTACT_DAMAGE_PER_MPS * max(0.0, closing))
                if at_fault:
                    c.contact_strikes += 1
                    _add_penalty(c, now, reason, config.contact_penalty_s)
                    if c.contact_strikes >= config.max_contact_strikes:
                        _retire(c, "black_flag", config)
                if c.damage >= 1.0:
                    _retire(c, "damage", config)
                if c.retired:
                    _park(agents[c.index].state)


def _overlap(a, a_params, b, b_params) -> tuple[tuple[float, float], float] | None:
    """Separating-axis test for two car bodies: (unit normal from a to b, depth), or None if apart."""
    centre = (b[0] - a[0], b[1] - a[1])
    boxes = [
        (math.cos(s[4]), math.sin(s[4]), p["length"] / 2, p["width"] / 2) for s, p in ((a, a_params), (b, b_params))
    ]
    best: tuple[tuple[float, float], float] | None = None
    for cos, sin, _, _ in boxes:
        for ax, ay in ((cos, sin), (-sin, cos)):
            reach = sum(hl * abs(c * ax + s * ay) + hw * abs(-s * ax + c * ay) for c, s, hl, hw in boxes)
            d = centre[0] * ax + centre[1] * ay
            depth = reach - abs(d)
            if depth <= 0:
                return None
            if best is None or depth < best[1]:
                sign = 1.0 if d >= 0 else -1.0
                best = ((ax * sign, ay * sign), depth)
    return best


def _park(state) -> None:
    """Keep the retired car's last pose for broadcast callbacks."""
    state[[2, 3, 5, 6]] = 0.0  # steering, speed, yaw rate, slip


def _velocity(state) -> tuple[float, float]:
    heading = state[4] + state[6]  # yaw plus slip angle
    return state[3] * math.cos(heading), state[3] * math.sin(heading)


def _set_speed(state, vx: float, vy: float) -> None:
    heading = state[4] + state[6]
    state[3] = max(0.0, vx * math.cos(heading) + vy * math.sin(heading))


def _latency(values: list[float]) -> dict[str, float]:
    lat = np.asarray(values) if values else np.zeros(1)
    return {key: round(float(np.percentile(lat, q)), 2) for key, q in (("p50", 50), ("p99", 99), ("max", 100))}


def _sporting_results(car: Car) -> dict[str, Any]:
    return {
        "strikes": car.strikes,
        "track_limit_strikes": car.strikes - car.wall_strikes,
        "wall_strikes": car.wall_strikes,
        "contact_strikes": car.contact_strikes,
        "retired": car.retired,
        "retired_reason": car.retired,
        "contacts": car.contacts,
        "penalty_s": car.penalty_s,
        "penalties": car.penalties,
        "late_replies": car.late_replies,
        "late_reply_events": car.late_reply_events,
    }


def _results(cars: list[Car], ego: int, length: float, config: RaceConfig, t: float) -> dict[str, Any]:
    def key(car: Car) -> tuple[float, float]:
        if car.finished_at is not None:
            return 0, car.finished_at + car.penalty_s
        return 1, -car.travelled

    order = sorted(cars, key=key)
    me = cars[ego]
    result = {
        "track": config.track,
        "laps": config.laps,
        "position": order.index(me) + 1,
        "cars": len(cars),
        "finished": me.finished_at is not None,
        "race_time_s": round(me.finished_at, 2) if me.finished_at else None,
        **_sporting_results(me),
        "adjusted_race_time_s": round(me.finished_at + me.penalty_s, 2) if me.finished_at is not None else None,
        "sim_time_s": round(t, 2),
        "laps_completed": config.laps
        if me.finished_at is not None
        else round(min(config.laps, max(0.0, me.travelled) / length), 2),
        "stops": me.stops,
        "compounds_used": list(dict.fromkeys(me.compounds_used)),
        "scores": me.finished_at is not None and me.stops >= 1 and len(set(me.compounds_used)) >= 2,
        "damage": round(me.damage, 3),
        "final_tyre_wear": round(float(me.wear), 3),
        "latency_ms": _latency(me.latencies),
        "steps_over_warn_ms": sum(v > config.warn_ms for v in me.latencies),
        "steps_over_50ms": sum(v > 50.0 for v in me.latencies),
        "missed_deadlines": me.late_replies,
        "classification": [
            {
                "car": c.index,
                "you": c.index == ego,
                "policy": c.act is not None,
                "laps": config.laps
                if c.finished_at is not None
                else round(min(config.laps, max(0.0, c.travelled) / length), 2),
                "stops": c.stops,
                "compounds": list(dict.fromkeys(c.compounds_used)),
                "damage": round(c.damage, 3),
                **_sporting_results(c),
                "race_time_s": round(c.finished_at, 2) if c.finished_at else None,
                "adjusted_race_time_s": round(c.finished_at + c.penalty_s, 2) if c.finished_at is not None else None,
            }
            for c in order
        ],
    }
    others = [value for car in cars if car.act is not None and car.index != ego for value in car.latencies]
    if others:
        result["opponent_latency_ms"] = _latency(others)
    return result
