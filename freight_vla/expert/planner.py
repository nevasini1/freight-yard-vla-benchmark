"""Grid-based path planner.

A* on a coarse occupancy grid of the yard. The path is post-processed into a
sequence of waypoints (with reverse hints for dock_reverse scenarios).
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from ..sim import scenarios as sc
from ..sim.yard_env import YardVLAEnv


GRID_RES = 0.5  # meters per cell
ROBOT_RADIUS = 2.3  # for inflation; > ego half-diagonal + safety margin


@dataclass
class Plan:
    waypoints: list[tuple[float, float]]   # in world meters
    reverse: bool                          # if True, expert should approach in reverse


def _build_occupancy(scenario: sc.Scenario) -> np.ndarray:
    W = int(math.ceil(sc.YARD_W / GRID_RES))
    H = int(math.ceil((sc.YARD_H + sc.DOCK_DEPTH) / GRID_RES))
    occ = np.zeros((H, W), dtype=np.uint8)
    # Inflate obstacles.
    for o in scenario.obstacles:
        r_cells = int(math.ceil((o.radius + ROBOT_RADIUS) / GRID_RES))
        cx = int(o.x / GRID_RES)
        cy = int(o.y / GRID_RES)
        for dy in range(-r_cells, r_cells + 1):
            for dx in range(-r_cells, r_cells + 1):
                if dx * dx + dy * dy <= r_cells * r_cells:
                    x = cx + dx
                    y = cy + dy
                    if 0 <= x < W and 0 <= y < H:
                        occ[y, x] = 1
    return occ


def _astar(occ: np.ndarray, start_xy: tuple[float, float], goal_xy: tuple[float, float]) -> list[tuple[float, float]] | None:
    H, W = occ.shape
    sx, sy = int(start_xy[0] / GRID_RES), int(start_xy[1] / GRID_RES)
    gx, gy = int(goal_xy[0] / GRID_RES), int(goal_xy[1] / GRID_RES)
    sx, sy = np.clip([sx, sy], [0, 0], [W - 1, H - 1])
    gx, gy = np.clip([gx, gy], [0, 0], [W - 1, H - 1])
    sx, sy, gx, gy = int(sx), int(sy), int(gx), int(gy)
    if occ[sy, sx] or occ[gy, gx]:
        # Push to nearest free cell.
        sy, sx = _nearest_free(occ, sy, sx)
        gy, gx = _nearest_free(occ, gy, gx)
    open_set: list = []
    heapq.heappush(open_set, (0.0, (sx, sy)))
    came: dict = {}
    gscore: dict = {(sx, sy): 0.0}
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    while open_set:
        _, (cx, cy) = heapq.heappop(open_set)
        if (cx, cy) == (gx, gy):
            path = [(cx, cy)]
            while (cx, cy) in came:
                cx, cy = came[(cx, cy)]
                path.append((cx, cy))
            path.reverse()
            return [(p[0] * GRID_RES + GRID_RES / 2, p[1] * GRID_RES + GRID_RES / 2) for p in path]
        for dx, dy in nbrs:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < W and 0 <= ny < H):
                continue
            if occ[ny, nx]:
                continue
            step = math.hypot(dx, dy) * GRID_RES
            tentative = gscore[(cx, cy)] + step
            if tentative < gscore.get((nx, ny), 1e9):
                came[(nx, ny)] = (cx, cy)
                gscore[(nx, ny)] = tentative
                h = math.hypot(nx - gx, ny - gy) * GRID_RES
                heapq.heappush(open_set, (tentative + h, (nx, ny)))
    return None


def _nearest_free(occ: np.ndarray, y: int, x: int) -> tuple[int, int]:
    H, W = occ.shape
    for r in range(1, 10):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and not occ[ny, nx]:
                    return ny, nx
    return y, x


def plan_for_scenario(scenario: sc.Scenario) -> Plan:
    occ = _build_occupancy(scenario)
    ex, ey, _, _ = scenario.ego_start
    gx, gy, gyaw = scenario.goal

    if scenario.is_reverse_required:
        # Ego spawns at a staging pose already facing south. Reverse straight
        # north into the dock; waypoints are checkpoints along the corridor.
        wp_reverse = [(ex, ey), (gx, gy - 2.5), (gx, gy - 0.5), (gx, gy)]
        return Plan(waypoints=wp_reverse, reverse=True)

    # Forward docking: plan to a staging point ~4m south of the dock so the
    # final approach is along the dock's normal, then a short straight finish.
    stage_x = gx
    stage_y = max(gy - 4.0, ey + 1.0)
    wp_main = _astar(occ, (ex, ey), (stage_x, stage_y))
    if wp_main is None:
        wp_main = [(ex, ey), (stage_x, stage_y)]
    finish = [(gx, gy - 1.5), (gx, gy)]
    return Plan(waypoints=wp_main + finish, reverse=False)


def downsample_waypoints(wp: list[tuple[float, float]], step: float = 1.5) -> list[tuple[float, float]]:
    if not wp:
        return wp
    out = [wp[0]]
    for p in wp[1:]:
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= step:
            out.append(p)
    if out[-1] != wp[-1]:
        out.append(wp[-1])
    return out
