"""YardVLAEnv — closed-loop freight-yard simulator.

Observation is multi-modal: BEV image, state vector, language instruction.
Action is a continuous chunk of shape [horizon, 2] (steer, accel).

Determinism:
- Same (scenario_type, seed) reproduces identical initial scenario.
- Same action sequence reproduces identical trajectory.

State update is bicycle model (rear-axle kinematic) at 10Hz inner ticks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import scenarios as sc
from . import render as rd
from ..utils.geometry import wrap_angle, dist, seg_circle_intersect


HORIZON = 10            # default action chunk length
STATE_DIM = 12


@dataclass
class EnvState:
    ego: tuple[float, float, float, float]  # x, y, yaw, speed
    crossing_xy: tuple[float, float] | None
    crossing_progress: float  # 0..1 along its path
    step_idx: int
    crossing_active: bool
    done: bool = False
    success: bool = False
    collision: bool = False
    timeout: bool = False
    rule_violations: int = 0
    near_misses: int = 0
    last_intervention_reason: str = ""
    max_jerk: float = 0.0
    prev_accel: float = 0.0
    path_length: float = 0.0


@dataclass
class StepInfo:
    success: bool = False
    collision: bool = False
    timeout: bool = False
    rule_violation: bool = False
    near_miss: bool = False
    rule_violation_reasons: list[str] = field(default_factory=list)


def build_state_vector(scenario: sc.Scenario, state: EnvState) -> np.ndarray:
    ex, ey, eyaw, espeed = state.ego
    gx, gy, gyaw = scenario.goal
    d_goal = math.hypot(ex - gx, ey - gy)
    head_err = wrap_angle(math.atan2(gy - ey, gx - ex) - eyaw)

    # Nearest static obstacle distance.
    nearest = 50.0
    for o in scenario.obstacles:
        dd = math.hypot(o.x - ex, o.y - ey) - o.radius
        if dd < nearest:
            nearest = dd
    # Crossing agent included in nearest distance.
    if state.crossing_xy is not None:
        nearest = min(nearest, math.hypot(state.crossing_xy[0] - ex, state.crossing_xy[1] - ey) - 0.6)
    nearest = max(nearest, 0.0)

    is_reversing_allowed = 1.0 if scenario.is_reverse_required else 0.0

    route_blocked = 0.0
    if state.crossing_xy is not None:
        # Active crossing in front of ego counts as blocked.
        cx_, cy_ = state.crossing_xy
        # 'in front' = positive projection on ego heading.
        fwd = (cx_ - ex) * math.cos(eyaw) + (cy_ - ey) * math.sin(eyaw)
        if fwd > 0 and math.hypot(cx_ - ex, cy_ - ey) < 8.0:
            route_blocked = 1.0

    vec = np.array([
        ex, ey, eyaw, espeed,
        gx, gy, gyaw,
        d_goal, head_err,
        nearest,
        is_reversing_allowed,
        route_blocked,
    ], dtype=np.float32)
    assert vec.shape == (STATE_DIM,)
    return vec


def normalize_state(s: np.ndarray) -> np.ndarray:
    """Map raw state to roughly [-1, 1] for stable training."""
    n = s.copy().astype(np.float32)
    n[0] = (n[0] / sc.YARD_W) * 2 - 1  # ex
    n[1] = (n[1] / sc.YARD_H) * 2 - 1  # ey
    n[2] = n[2] / math.pi              # eyaw
    n[3] = n[3] / sc.EGO_MAX_SPEED     # speed
    n[4] = (n[4] / sc.YARD_W) * 2 - 1  # gx
    n[5] = (n[5] / sc.YARD_H) * 2 - 1  # gy
    n[6] = n[6] / math.pi              # gyaw
    n[7] = n[7] / 50.0                 # d_goal
    n[8] = n[8] / math.pi              # head_err
    n[9] = n[9] / 20.0                 # nearest obstacle
    # n[10], n[11] already 0/1
    return n


class YardVLAEnv:
    """Gymnasium-style environment.

    Two stepping modes:
      - step(action_2): execute a single dt=0.1s inner tick.
      - step_chunk(action_chunk_T2): execute T inner ticks; returns final obs and reward.

    Closed-loop benchmarking uses step_chunk so policies see one obs per chunk.
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, image_size: int = 64, horizon: int = HORIZON, max_steps: int = sc.MAX_STEPS):
        self.image_size = image_size
        self.horizon = horizon
        self.max_steps = max_steps
        self.scenario: sc.Scenario | None = None
        self.state: EnvState | None = None

    # ---- Lifecycle ----

    def reset(self, scenario_type: str = "dock_forward", seed: int = 0) -> dict:
        self.scenario = sc.make_scenario(scenario_type, seed)
        self.state = EnvState(
            ego=self.scenario.ego_start,
            crossing_xy=None,
            crossing_progress=0.0,
            step_idx=0,
            crossing_active=False,
        )
        # Place crossing agent at path start initially (visible if not delayed).
        if self.scenario.crossing is not None:
            self.state.crossing_xy = self.scenario.crossing.path[0]
        return self._get_obs()

    # ---- Stepping ----

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        """Single inner tick (dt=0.1s). action shape: (2,)."""
        assert self.state is not None and self.scenario is not None
        steer = float(np.clip(action[0], -1.0, 1.0))
        accel = float(np.clip(action[1], -1.0, 1.0))

        ex, ey, eyaw, espeed = self.state.ego
        # Bicycle kinematics with command scaling.
        delta = steer * sc.EGO_MAX_STEER
        a_mps2 = accel * sc.EGO_MAX_ACCEL

        new_speed = espeed + a_mps2 * sc.EGO_DT
        new_speed = float(np.clip(new_speed, sc.EGO_MIN_SPEED, sc.EGO_MAX_SPEED))
        new_yaw = wrap_angle(eyaw + (new_speed / sc.EGO_WHEELBASE) * math.tan(delta) * sc.EGO_DT)
        new_x = ex + new_speed * math.cos(new_yaw) * sc.EGO_DT
        new_y = ey + new_speed * math.sin(new_yaw) * sc.EGO_DT

        # Update crossing agent.
        self._update_crossing()

        # Jerk / path length bookkeeping.
        jerk = abs(a_mps2 - self.state.prev_accel) / sc.EGO_DT
        if jerk > self.state.max_jerk:
            self.state.max_jerk = jerk
        self.state.prev_accel = a_mps2
        self.state.path_length += math.hypot(new_x - ex, new_y - ey)

        # Commit move.
        self.state.ego = (new_x, new_y, new_yaw, new_speed)
        self.state.step_idx += 1

        info = StepInfo()

        # Collision check (segment from old to new center vs obstacle circles).
        for o in self.scenario.obstacles:
            r = o.radius + 0.55  # treat ego as ~1.1m circle for crude check
            if seg_circle_intersect((ex, ey), (new_x, new_y), (o.x, o.y), r):
                info.collision = True
                break
        if not info.collision and self.state.crossing_xy is not None:
            cx_, cy_ = self.state.crossing_xy
            if math.hypot(new_x - cx_, new_y - cy_) < 1.3:
                info.collision = True

        # Near miss (without collision).
        if not info.collision:
            min_d = self._nearest_obstacle_distance()
            if min_d < sc.NEAR_MISS_DIST:
                info.near_miss = True
                self.state.near_misses += 1

        # Geofence violation = collision-equivalent.
        if not (0 <= new_x <= sc.YARD_W and 0 <= new_y <= sc.YARD_H + sc.DOCK_DEPTH):
            info.collision = True

        # Rule: speed in dock zone.
        for did in range(sc.NUM_DOCKS):
            dx, dy, _ = sc.dock_pose(did)
            if math.hypot(new_x - dx, new_y - dy) < sc.DOCK_ZONE_RADIUS:
                if abs(new_speed) > sc.DOCK_SPEED_LIMIT + 0.05:
                    info.rule_violation = True
                    info.rule_violation_reasons.append("dock_zone_speeding")
                break

        # Rule: crossing-priority yield. If a priority agent is near an active
        # crossing zone, ego must not be inside that zone moving.
        if self.scenario.crossing is not None and self.state.crossing_active:
            cx_, cy_ = self.state.crossing_xy
            if math.hypot(new_x - cx_, new_y - cy_) < sc.CROSSING_ZONE_RADIUS and abs(new_speed) > 0.3:
                info.rule_violation = True
                info.rule_violation_reasons.append("failed_to_yield")

        if info.rule_violation:
            self.state.rule_violations += 1

        # Wrong-dock rule (for ambiguous_goal_language): entering a decoy dock zone.
        if self.scenario.scenario_type == "ambiguous_goal_language":
            for did in self.scenario.decoy_dock_ids:
                dx, dy, _ = sc.dock_pose(did)
                if math.hypot(new_x - dx, new_y - dy) < 1.5:
                    info.rule_violation = True
                    info.rule_violation_reasons.append("wrong_dock_entry")
                    self.state.rule_violations += 1
                    break

        if info.collision:
            self.state.collision = True
            self.state.done = True

        # Success check.
        gx, gy, gyaw = self.scenario.goal
        if (
            math.hypot(new_x - gx, new_y - gy) < sc.GOAL_POS_TOL
            and abs(wrap_angle(new_yaw - gyaw)) < sc.GOAL_YAW_TOL
            and abs(new_speed) < sc.GOAL_SPEED_TOL
        ):
            info.success = True
            self.state.success = True
            self.state.done = True

        if not self.state.done and self.state.step_idx >= self.max_steps:
            info.timeout = True
            self.state.timeout = True
            self.state.done = True

        terminated = bool(info.collision or info.success)
        truncated = bool(info.timeout)

        reward = self._reward(info)
        return self._get_obs(), reward, terminated, truncated, _info_dict(info)

    def step_chunk(self, chunk: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        """Execute up to horizon inner steps; stops early on done."""
        chunk = np.asarray(chunk, dtype=np.float32)
        assert chunk.shape == (self.horizon, 2), f"chunk shape {chunk.shape}, expected ({self.horizon}, 2)"
        agg_reward = 0.0
        last_info: dict = {}
        terminated = truncated = False
        for i in range(self.horizon):
            _, r, term, trunc, info = self.step(chunk[i])
            agg_reward += r
            last_info = info
            terminated = term
            truncated = trunc
            if term or trunc:
                break
        return self._get_obs(), agg_reward, terminated, truncated, last_info

    # ---- Internals ----

    def _update_crossing(self) -> None:
        if self.scenario is None or self.state is None or self.scenario.crossing is None:
            return
        c = self.scenario.crossing
        if self.state.step_idx < c.start_delay_steps:
            return
        # Move along path with speed.
        p0 = np.array(c.path[0], dtype=np.float64)
        p1 = np.array(c.path[-1], dtype=np.float64)
        total = float(np.linalg.norm(p1 - p0))
        if total < 1e-6:
            return
        if self.state.crossing_progress >= 1.0:
            # Crossing has finished; agent has left the yard, no longer a priority.
            self.state.crossing_active = False
            self.state.crossing_xy = None
            return
        self.state.crossing_active = True
        self.state.crossing_progress = min(1.0, self.state.crossing_progress + (c.speed * sc.EGO_DT) / total)
        pos = p0 + (p1 - p0) * self.state.crossing_progress
        self.state.crossing_xy = (float(pos[0]), float(pos[1]))

    def _nearest_obstacle_distance(self) -> float:
        ex, ey = self.state.ego[0], self.state.ego[1]
        nearest = 50.0
        for o in self.scenario.obstacles:
            dd = math.hypot(o.x - ex, o.y - ey) - o.radius
            if dd < nearest:
                nearest = dd
        if self.state.crossing_xy is not None:
            cx_, cy_ = self.state.crossing_xy
            dd = math.hypot(cx_ - ex, cy_ - ey) - 0.6
            if dd < nearest:
                nearest = dd
        return max(nearest, 0.0)

    def _reward(self, info: StepInfo) -> float:
        """Sparse-ish reward used only for logging; policies are trained via BC."""
        r = 0.0
        gx, gy, _ = self.scenario.goal
        ex, ey = self.state.ego[0], self.state.ego[1]
        r -= 0.001 * math.hypot(ex - gx, ey - gy)
        if info.collision: r -= 5.0
        if info.success:   r += 10.0
        if info.rule_violation: r -= 0.5
        return r

    def _get_obs(self) -> dict:
        assert self.scenario is not None and self.state is not None
        image = rd.render_bev(self.scenario, self.state, image_size=self.image_size)
        state_vec = build_state_vector(self.scenario, self.state)
        return {
            "image": image,
            "state": state_vec,
            "state_normalized": normalize_state(state_vec),
            "instruction": self.scenario.instruction,
            "scenario_type": self.scenario.scenario_type,
            "scenario_seed": self.scenario.seed,
            "step_idx": self.state.step_idx,
        }

    # ---- Snapshot / restore (for hard-negative mining and shield) ----

    def snapshot(self) -> dict:
        assert self.state is not None and self.scenario is not None
        return {
            "scenario_type": self.scenario.scenario_type,
            "seed": self.scenario.seed,
            "ego": tuple(self.state.ego),
            "crossing_xy": (None if self.state.crossing_xy is None else tuple(self.state.crossing_xy)),
            "crossing_progress": self.state.crossing_progress,
            "step_idx": self.state.step_idx,
            "crossing_active": self.state.crossing_active,
            "rule_violations": self.state.rule_violations,
            "near_misses": self.state.near_misses,
            "max_jerk": self.state.max_jerk,
            "prev_accel": self.state.prev_accel,
            "path_length": self.state.path_length,
        }

    def restore(self, snap: dict) -> dict:
        self.scenario = sc.make_scenario(snap["scenario_type"], snap["seed"])
        self.state = EnvState(
            ego=tuple(snap["ego"]),
            crossing_xy=(None if snap["crossing_xy"] is None else tuple(snap["crossing_xy"])),
            crossing_progress=snap["crossing_progress"],
            step_idx=snap["step_idx"],
            crossing_active=snap["crossing_active"],
            rule_violations=snap["rule_violations"],
            near_misses=snap["near_misses"],
            max_jerk=snap["max_jerk"],
            prev_accel=snap["prev_accel"],
            path_length=snap["path_length"],
        )
        return self._get_obs()


def _info_dict(info: StepInfo) -> dict:
    return {
        "success": info.success,
        "collision": info.collision,
        "timeout": info.timeout,
        "rule_violation": info.rule_violation,
        "near_miss": info.near_miss,
        "rule_violation_reasons": list(info.rule_violation_reasons),
    }
