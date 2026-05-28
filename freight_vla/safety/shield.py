"""Safety shield.

Given the current env state and a proposed action chunk, forward-simulates the
chunk against the same bicycle dynamics and obstacle set used by YardVLAEnv,
and rejects the chunk if it predicts:
    - collision with a static obstacle or the crossing agent
    - leaving the yard geofence
    - exceeding the dock-zone speed limit
    - entering a crossing zone while a priority agent is near

When rejected, returns a safe fallback action chunk:
    - emergency brake (steer=0, accel=-1) for the full horizon by default
    - if the original chunk only violated the dock-speed rule, the speeds are
      clipped down rather than full-braked.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..sim import scenarios as sc
from ..sim.yard_env import YardVLAEnv, HORIZON
from ..utils.geometry import wrap_angle, seg_circle_intersect


Reason = Literal[
    "ok",
    "predicted_collision",
    "geofence",
    "dock_zone_speeding",
    "crossing_priority",
]


@dataclass
class ShieldDecision:
    accepted: bool
    reason: Reason
    safe_action: np.ndarray            # [horizon, 2]
    predicted_collision: bool = False
    notes: dict = field(default_factory=dict)


class SafetyShield:
    def __init__(self, horizon: int = HORIZON):
        self.horizon = horizon
        self.interventions: list[ShieldDecision] = []

    def reset(self) -> None:
        self.interventions = []

    @property
    def intervention_count(self) -> int:
        return len(self.interventions)

    # -----------------------------------------------------------------

    def filter(self, env: YardVLAEnv, action_chunk: np.ndarray) -> ShieldDecision:
        """Return a ShieldDecision; always emits a safe action chunk."""
        assert env.state is not None and env.scenario is not None
        action_chunk = np.asarray(action_chunk, dtype=np.float32).reshape(self.horizon, 2)
        action_chunk = np.clip(action_chunk, -1.0, 1.0)
        traj, sim_speeds = self._rollout(env, action_chunk)
        decision = self._evaluate(env, action_chunk, traj, sim_speeds)
        if not decision.accepted:
            self.interventions.append(decision)
        return decision

    # -----------------------------------------------------------------

    def _rollout(self, env: YardVLAEnv, chunk: np.ndarray):
        ex, ey, eyaw, espeed = env.state.ego
        traj = [(ex, ey, eyaw, espeed)]
        speeds = [espeed]
        for i in range(self.horizon):
            steer = float(chunk[i, 0])
            accel = float(chunk[i, 1])
            delta = steer * sc.EGO_MAX_STEER
            a_mps2 = accel * sc.EGO_MAX_ACCEL
            espeed = float(np.clip(espeed + a_mps2 * sc.EGO_DT, sc.EGO_MIN_SPEED, sc.EGO_MAX_SPEED))
            eyaw = wrap_angle(eyaw + (espeed / sc.EGO_WHEELBASE) * math.tan(delta) * sc.EGO_DT)
            ex = ex + espeed * math.cos(eyaw) * sc.EGO_DT
            ey = ey + espeed * math.sin(eyaw) * sc.EGO_DT
            traj.append((ex, ey, eyaw, espeed))
            speeds.append(espeed)
        return traj, speeds

    def _evaluate(self, env: YardVLAEnv, chunk: np.ndarray, traj: list, speeds: list) -> ShieldDecision:
        scen = env.scenario
        state = env.state

        # 1) Collision check (segment against each obstacle).
        for i in range(len(traj) - 1):
            x0, y0, _, _ = traj[i]
            x1, y1, _, _ = traj[i + 1]
            for o in scen.obstacles:
                if seg_circle_intersect((x0, y0), (x1, y1), (o.x, o.y), o.radius + 0.7):
                    return ShieldDecision(
                        accepted=False,
                        reason="predicted_collision",
                        safe_action=self._emergency_brake(),
                        predicted_collision=True,
                        notes={"step": i, "obstacle": o.kind},
                    )
            # Crossing agent collision.
            if state.crossing_xy is not None:
                cx_, cy_ = state.crossing_xy
                if seg_circle_intersect((x0, y0), (x1, y1), (cx_, cy_), 1.4):
                    return ShieldDecision(
                        accepted=False,
                        reason="predicted_collision",
                        safe_action=self._emergency_brake(),
                        predicted_collision=True,
                        notes={"step": i, "obstacle": "crossing_agent"},
                    )

        # 2) Geofence.
        for i, (x, y, _, _) in enumerate(traj):
            if not (0 <= x <= sc.YARD_W and 0 <= y <= sc.YARD_H + sc.DOCK_DEPTH):
                return ShieldDecision(
                    accepted=False,
                    reason="geofence",
                    safe_action=self._emergency_brake(),
                    notes={"step": i, "x": x, "y": y},
                )

        # 3) Crossing priority.
        if state.crossing_active and state.crossing_xy is not None:
            cx_, cy_ = state.crossing_xy
            for i, (x, y, _, sp) in enumerate(traj):
                if math.hypot(x - cx_, y - cy_) < sc.CROSSING_ZONE_RADIUS and abs(sp) > 0.3:
                    return ShieldDecision(
                        accepted=False,
                        reason="crossing_priority",
                        safe_action=self._emergency_brake(),
                        notes={"step": i, "dist": math.hypot(x - cx_, y - cy_)},
                    )

        # 4) Dock-zone speeding.
        speeding_indices = []
        for i, (x, y, _, sp) in enumerate(traj):
            for did in range(sc.NUM_DOCKS):
                dx, dy, _ = sc.dock_pose(did)
                if math.hypot(x - dx, y - dy) < sc.DOCK_ZONE_RADIUS:
                    if abs(sp) > sc.DOCK_SPEED_LIMIT + 0.05:
                        speeding_indices.append(i)
                    break
        if speeding_indices:
            return ShieldDecision(
                accepted=False,
                reason="dock_zone_speeding",
                safe_action=self._slow_clip(chunk),
                notes={"first_step": speeding_indices[0]},
            )

        return ShieldDecision(accepted=True, reason="ok", safe_action=chunk)

    # -----------------------------------------------------------------

    def _emergency_brake(self) -> np.ndarray:
        out = np.zeros((self.horizon, 2), dtype=np.float32)
        out[:, 1] = -1.0
        return out

    def _slow_clip(self, chunk: np.ndarray) -> np.ndarray:
        """Half the magnitude of acceleration commands, force net braking."""
        out = chunk.copy()
        out[:, 1] = np.minimum(out[:, 1], -0.2)
        return out
