import numpy as np

from freight_vla.sim.yard_env import YardVLAEnv, HORIZON
from freight_vla.sim.scenarios import SCENARIO_TYPES


def test_reset_is_deterministic_per_seed():
    env_a = YardVLAEnv(image_size=64)
    env_b = YardVLAEnv(image_size=64)
    for st in SCENARIO_TYPES:
        obs_a = env_a.reset(st, seed=123)
        obs_b = env_b.reset(st, seed=123)
        np.testing.assert_array_equal(obs_a["image"], obs_b["image"])
        np.testing.assert_array_equal(obs_a["state"], obs_b["state"])
        assert obs_a["instruction"] == obs_b["instruction"]


def test_same_actions_same_trajectory():
    env_a = YardVLAEnv(image_size=64)
    env_b = YardVLAEnv(image_size=64)
    env_a.reset("yard_to_dock", seed=7)
    env_b.reset("yard_to_dock", seed=7)
    rng = np.random.default_rng(0)
    for _ in range(15):
        chunk = rng.uniform(-1, 1, size=(HORIZON, 2)).astype(np.float32)
        obs_a, r_a, t_a, tr_a, info_a = env_a.step_chunk(chunk)
        obs_b, r_b, t_b, tr_b, info_b = env_b.step_chunk(chunk)
        np.testing.assert_allclose(obs_a["state"], obs_b["state"], rtol=0, atol=0)
        np.testing.assert_array_equal(obs_a["image"], obs_b["image"])
        assert r_a == r_b and t_a == t_b and tr_a == tr_b
        if t_a or tr_a:
            break


def test_different_seed_changes_scenario():
    env = YardVLAEnv(image_size=64)
    obs_1 = env.reset("dock_forward", seed=1)
    obs_2 = env.reset("dock_forward", seed=2)
    assert not np.array_equal(obs_1["state"], obs_2["state"])


def test_snapshot_restore_round_trip():
    env = YardVLAEnv(image_size=64)
    env.reset("occluded_forklift_crossing", seed=42)
    rng = np.random.default_rng(0)
    for _ in range(5):
        env.step_chunk(rng.uniform(-1, 1, size=(HORIZON, 2)).astype(np.float32))
    snap = env.snapshot()
    obs_after_restore = env.restore(snap)

    env2 = YardVLAEnv(image_size=64)
    env2.reset("occluded_forklift_crossing", seed=42)
    obs2 = env2.restore(snap)

    np.testing.assert_array_equal(obs_after_restore["image"], obs2["image"])
    np.testing.assert_array_equal(obs_after_restore["state"], obs2["state"])
