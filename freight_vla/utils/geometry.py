from __future__ import annotations

import math
import numpy as np


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_to_unit(yaw: float) -> tuple[float, float]:
    return math.cos(yaw), math.sin(yaw)


def dist(a, b) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def signed_lateral(target_xy, target_yaw, ego_xy) -> float:
    """Signed lateral offset of ego from a line through target_xy with heading target_yaw.
    Positive = left of the line."""
    cx, cy = math.cos(target_yaw), math.sin(target_yaw)
    dx = ego_xy[0] - target_xy[0]
    dy = ego_xy[1] - target_xy[1]
    return -cx * dy + cy * dx  # (-sin, cos) . (dx,dy) rotated; sign convention


def rect_contains(rect_xywh, p) -> bool:
    x, y, w, h = rect_xywh
    return x <= p[0] <= x + w and y <= p[1] <= y + h


def seg_circle_intersect(p1, p2, c, r) -> bool:
    """Check if segment p1->p2 intersects circle (c, r)."""
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    d = p2 - p1
    f = p1 - c
    a = float(np.dot(d, d))
    if a == 0.0:
        return float(np.linalg.norm(f)) <= r
    b = 2 * float(np.dot(f, d))
    cc = float(np.dot(f, f)) - r * r
    disc = b * b - 4 * a * cc
    if disc < 0:
        return False
    disc = math.sqrt(disc)
    t1 = (-b - disc) / (2 * a)
    t2 = (-b + disc) / (2 * a)
    return (0 <= t1 <= 1) or (0 <= t2 <= 1) or (t1 < 0 and t2 > 1)
