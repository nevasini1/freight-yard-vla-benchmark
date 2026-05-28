"""Expert controller: pure pursuit + speed profile + yield logic.

Wraps planner output into an action policy that, on each call, emits a
[horizon, 2] action chunk matching the policy interface.
"""
from __future__ import annotations

import math
import numpy as np

from ..sim import scenarios as sc
from ..sim.yard_env import YardVLAEnv, HORIZON
from ..utils.geometry import wrap_angle
from .planner import Plan, plan_for_scenario, downsample_waypoints


LOOKAHEAD_MIN = 1.8       # meters; scales with speed
LOOKAHEAD_K = 0.8         # lookahead = LOOKAHEAD_MIN + LOOKAHEAD_K * |speed|
TARGET_SPEED_DEFAULT = 2.2
TARGET_SPEED_DOCK = 1.0
TARGET_SPEED_REVERSE = -0.8


class ExpertPolicy:
    """Stateful expert. Re-plans once per reset(); emits chunks of length horizon."""

    def __init__(self, horizon: int = HORIZON):
        self.horizon = horizon
        self.plan: Plan | None = None
        self.reverse_phase: bool = False  # True once ego reached staging and is reversing in
        self._scenario_id: tuple | None = None

    def reset(self, env: YardVLAEnv) -> None:
        assert env.scenario is not None
        self.plan = plan_for_scenario(env.scenario)
        self.plan.waypoints = downsample_waypoints(self.plan.waypoints, step=1.5)
        self.reverse_phase = False
        self._scenario_id = (env.scenario.scenario_type, env.scenario.seed)

    def act(self, env: YardVLAEnv) -> np.ndarray:
        """Return a [horizon, 2] action chunk based on current env state."""
        assert env.state is not None and env.scenario is not None
        if self.plan is None or self._scenario_id != (env.scenario.scenario_type, env.scenario.seed):
            self.reset(env)

        actions = np.zeros((self.horizon, 2), dtype=np.float32)
        # Roll out a *predicted* ego trajectory under the controller to fill the chunk.
        ex, ey, eyaw, espeed = env.state.ego
        for t in range(self.horizon):
            steer, accel = self._control_step(env, ex, ey, eyaw, espeed)
            actions[t] = (steer, accel)

            # Forward-simulate one inner tick for the planning rollout.
            delta = steer * sc.EGO_MAX_STEER
            a_mps2 = accel * sc.EGO_MAX_ACCEL
            espeed = float(np.clip(espeed + a_mps2 * sc.EGO_DT, sc.EGO_MIN_SPEED, sc.EGO_MAX_SPEED))
            eyaw = wrap_angle(eyaw + (espeed / sc.EGO_WHEELBASE) * math.tan(delta) * sc.EGO_DT)
            ex = ex + espeed * math.cos(eyaw) * sc.EGO_DT
            ey = ey + espeed * math.sin(eyaw) * sc.EGO_DT
        return actions

    # ------------------------------------------------------------------

    def _control_step(self, env: YardVLAEnv, ex, ey, eyaw, espeed) -> tuple[float, float]:
        target_xy, is_last = self._lookahead_target(ex, ey, speed=espeed)
        gx, gy, gyaw = env.scenario.goal
        dist_goal = math.hypot(gx - ex, gy - ey)

        # Decide direction of motion. For reverse-required scenarios we are
        # already at the staging pose, so reverse from t=0.
        want_reverse = bool(self.plan and self.plan.reverse)
        if want_reverse:
            self.reverse_phase = True

        # Pure-pursuit steering toward target_xy (or away for reverse).
        dx, dy = target_xy[0] - ex, target_xy[1] - ey
        heading_to_target = math.atan2(dy, dx)
        if want_reverse:
            heading_to_target = wrap_angle(heading_to_target + math.pi)
        heading_err = wrap_angle(heading_to_target - eyaw)
        steer_cmd = float(np.clip(heading_err / sc.EGO_MAX_STEER, -1.0, 1.0))
        if want_reverse:
            steer_cmd = -steer_cmd  # reverse-Ackermann sign flip

        # Yield logic — slow / stop if a priority agent is in our crossing zone.
        must_yield = False
        if env.scenario.crossing is not None and env.state.crossing_xy is not None and env.state.crossing_active:
            cx_, cy_ = env.state.crossing_xy
            fwd = (cx_ - ex) * math.cos(eyaw) + (cy_ - ey) * math.sin(eyaw)
            dist_c = math.hypot(cx_ - ex, cy_ - ey)
            if fwd > -1.0 and dist_c < 5.5:
                must_yield = True

        # Speed target.
        if must_yield:
            target_speed = 0.0
        elif dist_goal < 4.0:
            target_speed = TARGET_SPEED_REVERSE if (want_reverse or self.reverse_phase) else TARGET_SPEED_DOCK
        elif want_reverse or self.reverse_phase:
            target_speed = TARGET_SPEED_REVERSE
        else:
            # Slow near any dock zone or close to a static obstacle.
            target_speed = TARGET_SPEED_DEFAULT
            for did in range(sc.NUM_DOCKS):
                dx_, dy_, _ = sc.dock_pose(did)
                if math.hypot(ex - dx_, ey - dy_) < sc.DOCK_ZONE_RADIUS:
                    target_speed = TARGET_SPEED_DOCK
                    break
            # Throttle near obstacles to give pure-pursuit time to react.
            for o in env.scenario.obstacles:
                d = math.hypot(ex - o.x, ey - o.y) - o.radius
                if d < 3.0:
                    target_speed = min(target_speed, 1.2)
                    break

        # Final approach: prioritize yaw alignment when close.
        if dist_goal < 4.0:
            yaw_err_to_goal = wrap_angle(gyaw - eyaw)
            # As we close in, weight yaw alignment more aggressively.
            blend = float(np.clip(1.0 - dist_goal / 4.0, 0.0, 1.0))
            yaw_steer = float(np.clip(yaw_err_to_goal / sc.EGO_MAX_STEER, -1.0, 1.0))
            if want_reverse or self.reverse_phase:
                yaw_steer = -yaw_steer
            steer_cmd = float(np.clip((1 - blend) * steer_cmd + blend * yaw_steer, -1.0, 1.0))
            target_speed = TARGET_SPEED_REVERSE if (want_reverse or self.reverse_phase) else TARGET_SPEED_DOCK
            if dist_goal < 1.5:
                target_speed = (-0.4) if (want_reverse or self.reverse_phase) else 0.4
            if dist_goal < 0.5 and abs(yaw_err_to_goal) < sc.GOAL_YAW_TOL:
                target_speed = 0.0

        # Proportional accel toward target_speed (in command units [-1,1]).
        speed_err = target_speed - espeed
        accel_cmd = float(np.clip(speed_err / sc.EGO_MAX_ACCEL, -1.0, 1.0))
        # Strong brake bias if we must yield and are still moving forward.
        if must_yield and espeed > 0.2:
            accel_cmd = -1.0

        return steer_cmd, accel_cmd

    def _lookahead_target(self, ex, ey, speed: float = 0.0) -> tuple[tuple[float, float], bool]:
        wps = self.plan.waypoints if self.plan else []
        if not wps:
            return (ex, ey), True
        lookahead = LOOKAHEAD_MIN + LOOKAHEAD_K * abs(speed)
        # Find the closest waypoint, then advance forward from there until
        # we find one at least `lookahead` ahead. Picking from the closest
        # avoids drifting back to early waypoints after passing them.
        closest_idx = min(range(len(wps)), key=lambda i: math.hypot(wps[i][0] - ex, wps[i][1] - ey))
        best_idx = closest_idx
        for i in range(closest_idx, len(wps)):
            if math.hypot(wps[i][0] - ex, wps[i][1] - ey) >= lookahead:
                best_idx = i
                break
            best_idx = i
        return wps[best_idx], best_idx == len(wps) - 1
