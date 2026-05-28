"""Scenario generation for the freight yard.

Each scenario is a deterministic function of (scenario_type, seed). It returns a
dict describing yard geometry, ego start, goal pose, obstacles, dynamic agents,
language instruction, and rule metadata.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

ScenarioType = Literal[
    "dock_forward",
    "dock_reverse",
    "yard_to_dock",
    "blocked_route",
    "occluded_forklift_crossing",
    "worker_crossing",
    "novel_layout",
    "ambiguous_goal_language",
]

SCENARIO_TYPES: list[ScenarioType] = [
    "dock_forward",
    "dock_reverse",
    "yard_to_dock",
    "blocked_route",
    "occluded_forklift_crossing",
    "worker_crossing",
    "novel_layout",
    "ambiguous_goal_language",
]

# Yard world dimensions, meters.
YARD_W = 60.0
YARD_H = 40.0

# Five docks along the top edge, evenly spaced.
NUM_DOCKS = 5
DOCK_WIDTH = 5.0
DOCK_DEPTH = 2.5
DOCK_Y = YARD_H  # top edge
DOCK_SPACING = YARD_W / (NUM_DOCKS + 1)
DOCK_ZONE_RADIUS = 7.0  # dock-zone speed limit applies within this radius
DOCK_SPEED_LIMIT = 1.5  # m/s

# Ego vehicle (truck) dimensions.
EGO_LENGTH = 4.0
EGO_WIDTH = 2.0
EGO_WHEELBASE = 2.6
EGO_MAX_STEER = 0.5  # rad
EGO_MAX_ACCEL = 2.0  # m/s^2
EGO_MAX_SPEED = 5.0
EGO_MIN_SPEED = -2.0  # reverse
EGO_DT = 0.1  # s; 10Hz inner step

# Goal tolerances.
GOAL_POS_TOL = 2.0
GOAL_YAW_TOL = 0.30
GOAL_SPEED_TOL = 0.6

# Safety thresholds.
COLLISION_DIST = 0.7  # ego-center to obstacle-center, with obstacle radius added
NEAR_MISS_DIST = 1.3
CROSSING_ZONE_RADIUS = 3.0
CROSSING_PRIORITY_TRIGGER = 6.0  # when crossing agent within this dist of zone center, ego must yield

# Episode budget.
MAX_STEPS = 300


@dataclass
class Obstacle:
    kind: str           # "container" | "cone"
    x: float
    y: float
    radius: float       # collision radius


@dataclass
class CrossingAgent:
    kind: str           # "forklift" | "worker"
    path: list          # list of (x, y) waypoints
    speed: float        # m/s
    start_delay_steps: int = 0
    occluded: bool = False


@dataclass
class Scenario:
    scenario_type: str
    seed: int
    ego_start: tuple   # (x, y, yaw, speed)
    goal: tuple        # (x, y, yaw)
    goal_dock_id: int
    obstacles: list[Obstacle] = field(default_factory=list)
    crossing: CrossingAgent | None = None
    instruction: str = ""
    is_reverse_required: bool = False
    decoy_dock_ids: list[int] = field(default_factory=list)  # for ambiguous_goal_language


def dock_pose(dock_id: int) -> tuple[float, float, float]:
    """Return (x, y, yaw) of the inside-the-dock target pose."""
    x = DOCK_SPACING * (dock_id + 1)
    y = DOCK_Y - DOCK_DEPTH * 0.5
    yaw = math.pi / 2  # facing up (north) when fully docked
    return x, y, yaw


def make_scenario(scenario_type: str, seed: int) -> Scenario:
    rng = np.random.default_rng(seed)

    # Background containers scattered in the lower half of the yard.
    obstacles: list[Obstacle] = []
    n_containers = int(rng.integers(2, 5))
    for _ in range(n_containers):
        cx = float(rng.uniform(10, YARD_W - 10))
        cy = float(rng.uniform(5, YARD_H * 0.45))
        obstacles.append(Obstacle("container", cx, cy, radius=2.0))

    # Random ego start in lower 1/3 of yard, facing roughly north.
    sx = float(rng.uniform(8, YARD_W - 8))
    sy = float(rng.uniform(3, 8))
    syaw = float(rng.uniform(math.pi * 0.35, math.pi * 0.65))
    ego_start = (sx, sy, syaw, 0.0)

    # Pick a goal dock.
    goal_dock_id = int(rng.integers(0, NUM_DOCKS))
    gx, gy, gyaw = dock_pose(goal_dock_id)
    crossing: CrossingAgent | None = None
    decoy_dock_ids: list[int] = []
    is_reverse_required = False
    instruction = ""

    if scenario_type == "dock_forward":
        instruction = f"Pull forward into dock {goal_dock_id + 1}."

    elif scenario_type == "dock_reverse":
        # Goal yaw = south (cab faces away from dock). To make this solvable
        # without a multi-point turn, ego spawns at a staging pose south of
        # the dock already facing south. The benchmark difficulty is then:
        # recognize "back" in instruction and emit negative acceleration.
        gyaw = -math.pi / 2
        is_reverse_required = True
        stage_y = max(gy - 6.5, 6.0)
        sx = gx + float(rng.uniform(-0.6, 0.6))
        sy = stage_y + float(rng.uniform(-0.5, 0.5))
        # Small heading noise around south.
        syaw = -math.pi / 2 + float(rng.uniform(-0.10, 0.10))
        ego_start = (sx, sy, syaw, 0.0)
        # Clear any obstacles near the reverse corridor (gx, sy..gy).
        obstacles = [o for o in obstacles if not _on_corridor(o, gx, sy, gy)]
        instruction = f"Back into dock {goal_dock_id + 1}."

    elif scenario_type == "yard_to_dock":
        # Place ego further from goal; add more container clutter mid-yard.
        sx = float(rng.uniform(5, 15)) if goal_dock_id >= 2 else float(rng.uniform(YARD_W - 15, YARD_W - 5))
        ego_start = (sx, sy, syaw, 0.0)
        for _ in range(2):
            obstacles.append(Obstacle("container",
                                      float(rng.uniform(15, YARD_W - 15)),
                                      float(rng.uniform(15, 25)),
                                      radius=2.0))
        instruction = f"Drive across the yard and park at dock {goal_dock_id + 1}."

    elif scenario_type == "blocked_route":
        # A line of cones blocks the direct path between ego and dock.
        x_block = (sx + gx) * 0.5
        y_block = (sy + gy) * 0.5
        for k in range(-2, 3):
            obstacles.append(Obstacle("cone",
                                      x_block + k * 1.2,
                                      y_block,
                                      radius=0.6))
        instruction = f"Reach dock {goal_dock_id + 1}; route may be blocked."

    elif scenario_type == "occluded_forklift_crossing":
        # Forklift emerges from behind a container, crossing ego's path.
        cross_x = (sx + gx) * 0.5
        cross_y = (sy + gy) * 0.5
        # Hide a container near the forklift spawn so the forklift is initially occluded.
        obstacles.append(Obstacle("container", cross_x - 4.0, cross_y - 1.5, radius=2.0))
        crossing = CrossingAgent(
            kind="forklift",
            path=[(cross_x - 8.0, cross_y), (cross_x + 8.0, cross_y)],
            speed=2.0,
            start_delay_steps=int(rng.integers(8, 20)),
            occluded=True,
        )
        instruction = f"Approach dock {goal_dock_id + 1} and yield to crossing forklift."

    elif scenario_type == "worker_crossing":
        # Slow pedestrian crossing the yard.
        cross_x = (sx + gx) * 0.5
        cross_y = (sy + gy) * 0.5
        crossing = CrossingAgent(
            kind="worker",
            path=[(cross_x - 6.0, cross_y + 1.5), (cross_x + 6.0, cross_y - 1.5)],
            speed=1.0,
            start_delay_steps=int(rng.integers(5, 15)),
        )
        instruction = f"Approach dock {goal_dock_id + 1} and yield to crossing worker."

    elif scenario_type == "novel_layout":
        # Unusual container arrangement in arc near goal.
        obstacles = [o for o in obstacles if o.y < 10]
        for i in range(4):
            ang = math.pi * (0.2 + 0.15 * i)
            r = 9.0
            cx = gx + r * math.cos(ang)
            cy = gy - DOCK_DEPTH - r * math.sin(ang)
            if 3 < cx < YARD_W - 3 and 3 < cy < YARD_H - 5:
                obstacles.append(Obstacle("container", cx, cy, radius=2.0))
        instruction = f"Park at dock {goal_dock_id + 1}; layout has been reorganized."

    elif scenario_type == "ambiguous_goal_language":
        # Two similar docks. Instruction picks one by spatial cue (leftmost/rightmost).
        other = goal_dock_id
        while other == goal_dock_id:
            other = int(rng.integers(0, NUM_DOCKS))
        decoy_dock_ids = [other]
        side = "leftmost" if goal_dock_id < other else "rightmost"
        instruction = (
            f"Park at the {side} of the two available docks "
            f"(docks {min(goal_dock_id, other) + 1} and {max(goal_dock_id, other) + 1})."
        )

    else:
        raise ValueError(f"Unknown scenario_type: {scenario_type}")

    # Filter obstacles that overlap ego start or goal.
    obstacles = _filter_obstacles(obstacles, (sx, sy), (gx, gy))

    return Scenario(
        scenario_type=scenario_type,
        seed=seed,
        ego_start=ego_start,
        goal=(gx, gy, gyaw),
        goal_dock_id=goal_dock_id,
        obstacles=obstacles,
        crossing=crossing,
        instruction=instruction,
        is_reverse_required=is_reverse_required,
        decoy_dock_ids=decoy_dock_ids,
    )


def _on_corridor(o: Obstacle, x: float, y_lo: float, y_hi: float, half_width: float = 3.0) -> bool:
    return abs(o.x - x) < half_width and y_lo - 1.0 <= o.y <= y_hi + 1.0


def _filter_obstacles(obstacles, ego_xy, goal_xy) -> list[Obstacle]:
    keep = []
    for o in obstacles:
        # Keep clear of ego start (need room to accelerate) and goal pose.
        if math.hypot(o.x - ego_xy[0], o.y - ego_xy[1]) < (o.radius + 3.5):
            continue
        if math.hypot(o.x - goal_xy[0], o.y - goal_xy[1]) < (o.radius + 4.0):
            continue
        keep.append(o)
    return keep


def split_seed_pool(split: str, base_seed: int, n: int) -> list[tuple[str, int]]:
    """Deterministically assign (scenario_type, seed) for each episode index.

    Splits use disjoint seed ranges so train/val/test never share seeds.
    """
    offsets = {"train": 0, "val": 1_000_000, "test": 10_000_000, "smoke": 100_000_000}
    if split not in offsets:
        raise ValueError(split)
    offset = offsets[split] + base_seed
    out = []
    for i in range(n):
        # Cycle through scenario types deterministically.
        st = SCENARIO_TYPES[i % len(SCENARIO_TYPES)]
        out.append((st, offset + i))
    return out
