"""Closed-loop evaluation runner.

Holds the held-out test seeds fixed across all policies so the comparison is
apples-to-apples. Records per-episode metrics + latency, optionally applies
the safety shield, and writes a JSON output that compare.py consumes.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ..sim.yard_env import YardVLAEnv, HORIZON
from ..sim import scenarios as sc
from ..safety.shield import SafetyShield
from ..utils.seed import seed_everything, resolve_device
from ..utils.geometry import wrap_angle
from . import policies as P
from . import metrics as M


def _run_episode(env: YardVLAEnv, policy, shield: SafetyShield | None, scenario_type: str, seed: int) -> M.EpisodeRecord:
    obs = env.reset(scenario_type, seed=seed)
    policy.reset(env)
    if shield is not None:
        shield.reset()
    latencies: list[float] = []
    chunks_decided = 0
    while True:
        t0 = time.perf_counter()
        chunk = policy.act(env)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
        chunks_decided += 1
        if shield is not None:
            dec = shield.filter(env, chunk)
            chunk = dec.safe_action
        _, _, term, trunc, _info = env.step_chunk(chunk)
        if term or trunc:
            break

    ex, ey, eyaw, _ = env.state.ego
    gx, gy, gyaw = env.scenario.goal
    pose_err = float(math.hypot(ex - gx, ey - gy))
    yaw_err = float(abs(wrap_angle(eyaw - gyaw)))
    intervention_count = shield.intervention_count if shield is not None else 0

    return M.EpisodeRecord(
        seed=seed,
        scenario_type=scenario_type,
        instruction=env.scenario.instruction,
        success=bool(env.state.success),
        collision=bool(env.state.collision),
        timeout=bool(env.state.timeout),
        rule_violations=int(env.state.rule_violations),
        near_misses=int(env.state.near_misses),
        time_to_goal_steps=int(env.state.step_idx) if env.state.success else 0,
        goal_pose_error_m=pose_err,
        goal_yaw_error_rad=yaw_err,
        path_length_m=float(env.state.path_length),
        max_jerk_mps3=float(env.state.max_jerk),
        intervention_count=intervention_count,
        intervention_rate=(intervention_count / max(chunks_decided, 1)),
        chunks_decided=chunks_decided,
        per_chunk_latency_ms=latencies,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=str, required=True, help="checkpoint path or 'expert'")
    p.add_argument("--policy-type", type=str, required=True, choices=P.POLICY_TYPES)
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--horizon", type=int, default=HORIZON)
    p.add_argument("--use-shield", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--name", type=str, default=None, help="Display name in the report")
    args = p.parse_args()

    seed_everything(args.seed)
    device = resolve_device(args.device)
    env = YardVLAEnv(image_size=args.image_size, horizon=args.horizon)
    policy = P.load_policy(args.policy_type, None if args.policy_type == "expert" else args.policy, device)
    shield = SafetyShield(horizon=args.horizon) if args.use_shield else None
    name = args.name or f"{args.policy_type}{'+shield' if args.use_shield else ''}"

    seeds = sc.split_seed_pool(args.split, args.seed, args.episodes)
    records: list[M.EpisodeRecord] = []
    for st, seed in tqdm(seeds, desc=name):
        rec = _run_episode(env, policy, shield, st, seed)
        records.append(rec)

    agg = M.aggregate(records)
    per_scen = M.per_scenario_breakdown(records)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "name": name,
        "policy_type": args.policy_type,
        "policy_path": args.policy,
        "use_shield": args.use_shield,
        "split": args.split,
        "n_episodes": len(records),
        "base_seed": args.seed,
        "device": device,
        "aggregate": agg,
        "per_scenario": per_scen,
        "episodes": [r.to_dict() for r in records],
    }, indent=2))
    print(json.dumps({"name": name, "aggregate": agg, "per_scenario": per_scen}, indent=2))


if __name__ == "__main__":
    main()
