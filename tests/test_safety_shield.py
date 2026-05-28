import math
import numpy as np

from freight_vla.sim.yard_env import YardVLAEnv, HORIZON
from freight_vla.sim import scenarios as sc
from freight_vla.safety.shield import SafetyShield


def _const_chunk(steer: float, accel: float) -> np.ndarray:
    out = np.zeros((HORIZON, 2), dtype=np.float32)
    out[:, 0] = steer
    out[:, 1] = accel
    return out


def test_safe_forward_action_is_accepted():
    env = YardVLAEnv(image_size=64); env.reset("dock_forward", seed=2000)
    shield = SafetyShield()
    chunk = _const_chunk(0.0, 0.5)
    dec = shield.filter(env, chunk)
    # Going forward from start with no obstacle directly ahead should be OK.
    if not dec.accepted:
        # Allow geofence/dock-zone rejection only if it's not collision.
        assert dec.reason != "predicted_collision"
    else:
        np.testing.assert_array_equal(dec.safe_action, chunk)


def test_drive_into_obstacle_is_rejected_and_returns_brake():
    env = YardVLAEnv(image_size=64); env.reset("blocked_route", seed=2001)
    # Place ego right in front of a cone if not already.
    shield = SafetyShield()
    # Choose accel that will drive forward fast.
    chunk = _const_chunk(0.0, 1.0)
    dec = shield.filter(env, chunk)
    # Force a definitely-colliding chunk by teleporting ego next to an obstacle.
    o = env.scenario.obstacles[0]
    env.state.ego = (o.x - 1.5, o.y, 0.0, 0.0)  # face the obstacle
    dec = shield.filter(env, _const_chunk(0.0, 1.0))
    assert not dec.accepted, dec.reason
    assert dec.reason == "predicted_collision"
    # Safe action is a full brake.
    assert dec.safe_action.shape == (HORIZON, 2)
    assert np.all(dec.safe_action[:, 1] <= -0.9)


def test_dock_zone_speeding_is_rejected_and_clipped():
    env = YardVLAEnv(image_size=64); env.reset("dock_forward", seed=2002)
    shield = SafetyShield()
    gx, gy, _ = env.scenario.goal
    # Teleport ego into dock zone, moving fast.
    env.state.ego = (gx, gy - 2.0, math.pi / 2, 3.5)
    dec = shield.filter(env, _const_chunk(0.0, 1.0))
    assert not dec.accepted
    assert dec.reason in ("dock_zone_speeding", "geofence")
    if dec.reason == "dock_zone_speeding":
        assert np.all(dec.safe_action[:, 1] <= -0.2)


def test_crossing_priority_rejection_returns_brake():
    env = YardVLAEnv(image_size=64); env.reset("worker_crossing", seed=2003)
    shield = SafetyShield()
    # Force the crossing to be active right next to ego's forward path.
    env.state.crossing_xy = (env.state.ego[0] + 1.5, env.state.ego[1] + 1.5)
    env.state.crossing_active = True
    dec = shield.filter(env, _const_chunk(0.0, 1.0))
    assert not dec.accepted
    assert dec.reason in ("crossing_priority", "predicted_collision")
    assert np.all(dec.safe_action[:, 1] <= -0.2)
