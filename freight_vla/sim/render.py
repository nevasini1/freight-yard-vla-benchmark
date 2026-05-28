"""Lightweight BEV renderer using PIL.

Renders the yard, docks, obstacles, ego, goal, and crossing agents to an
RGB image at the requested resolution. Deterministic given inputs.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw

from . import scenarios as sc

if TYPE_CHECKING:
    from .yard_env import EnvState


# Color palette (matplotlib-default-ish).
BG = (235, 235, 235)
YARD = (210, 210, 210)
DOCK = (170, 170, 170)
DOCK_GOAL = (90, 180, 90)
DOCK_DECOY = (200, 200, 90)
CONTAINER = (110, 110, 200)
CONE = (220, 130, 60)
EGO = (50, 50, 50)
EGO_HEAD = (220, 220, 30)
GOAL_MARK = (30, 160, 60)
FORKLIFT = (210, 60, 60)
WORKER = (60, 60, 210)
GRID = (220, 220, 220)


def _w2p(x: float, y: float, size: int) -> tuple[float, float]:
    """World coords (m) -> pixel coords. Origin bottom-left in world, top-left in image."""
    px = x / sc.YARD_W * size
    py = size - (y / sc.YARD_H * size)
    return px, py


def _scale(length_m: float, size: int) -> float:
    return length_m / sc.YARD_W * size


def render_bev(scenario, state, image_size: int = 64) -> np.ndarray:
    img = Image.new("RGB", (image_size, image_size), BG)
    d = ImageDraw.Draw(img)

    # Yard background.
    x0, y0 = _w2p(0, sc.YARD_H, image_size)
    x1, y1 = _w2p(sc.YARD_W, 0, image_size)
    d.rectangle([x0, y0, x1, y1], fill=YARD)

    # Coarse grid every 10m for visual context.
    for gx in range(0, int(sc.YARD_W) + 1, 10):
        a = _w2p(gx, 0, image_size)
        b = _w2p(gx, sc.YARD_H, image_size)
        d.line([a, b], fill=GRID, width=1)
    for gy in range(0, int(sc.YARD_H) + 1, 10):
        a = _w2p(0, gy, image_size)
        b = _w2p(sc.YARD_W, gy, image_size)
        d.line([a, b], fill=GRID, width=1)

    # Docks.
    for i in range(sc.NUM_DOCKS):
        cx = sc.DOCK_SPACING * (i + 1)
        x0, y0 = _w2p(cx - sc.DOCK_WIDTH / 2, sc.DOCK_Y, image_size)
        x1, y1 = _w2p(cx + sc.DOCK_WIDTH / 2, sc.DOCK_Y - sc.DOCK_DEPTH, image_size)
        if i == scenario.goal_dock_id:
            fill = DOCK_GOAL
        elif i in scenario.decoy_dock_ids:
            fill = DOCK_DECOY
        else:
            fill = DOCK
        d.rectangle([x0, y0, x1, y1], fill=fill, outline=(80, 80, 80))

    # Obstacles.
    for o in scenario.obstacles:
        cx, cy = _w2p(o.x, o.y, image_size)
        r = _scale(o.radius, image_size)
        color = CONTAINER if o.kind == "container" else CONE
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline=(60, 60, 60))

    # Crossing agent.
    if state.crossing_xy is not None:
        cx, cy = _w2p(*state.crossing_xy, image_size)
        r = _scale(0.6, image_size)
        color = FORKLIFT if scenario.crossing and scenario.crossing.kind == "forklift" else WORKER
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline=(0, 0, 0))

    # Goal marker (cross at goal pose).
    gx, gy, gyaw = scenario.goal
    px, py = _w2p(gx, gy, image_size)
    r = max(2, int(_scale(0.8, image_size)))
    d.line([(px - r, py), (px + r, py)], fill=GOAL_MARK, width=2)
    d.line([(px, py - r), (px, py + r)], fill=GOAL_MARK, width=2)

    # Ego (rectangle rotated by yaw).
    ex, ey, eyaw, _ = state.ego
    corners = _ego_corners_world(ex, ey, eyaw)
    px_corners = [_w2p(cx, cy, image_size) for cx, cy in corners]
    d.polygon(px_corners, fill=EGO, outline=(20, 20, 20))
    # Heading mark: small triangle at front.
    fx = ex + (sc.EGO_LENGTH * 0.55) * math.cos(eyaw)
    fy = ey + (sc.EGO_LENGTH * 0.55) * math.sin(eyaw)
    head_r = max(1.5, _scale(0.4, image_size))
    hx, hy = _w2p(fx, fy, image_size)
    d.ellipse([hx - head_r, hy - head_r, hx + head_r, hy + head_r], fill=EGO_HEAD)

    return np.asarray(img, dtype=np.uint8)


def _ego_corners_world(x: float, y: float, yaw: float) -> list[tuple[float, float]]:
    L = sc.EGO_LENGTH / 2
    W = sc.EGO_WIDTH / 2
    local = [(L, W), (L, -W), (-L, -W), (-L, W)]
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * lx - s * ly, y + s * lx + c * ly) for lx, ly in local]
