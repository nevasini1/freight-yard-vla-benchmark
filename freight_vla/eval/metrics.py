"""Closed-loop benchmark metrics + bootstrap CIs."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class EpisodeRecord:
    seed: int
    scenario_type: str
    instruction: str
    success: bool
    collision: bool
    timeout: bool
    rule_violations: int
    near_misses: int
    time_to_goal_steps: int        # inner steps; 0 if not successful
    goal_pose_error_m: float
    goal_yaw_error_rad: float
    path_length_m: float
    max_jerk_mps3: float
    intervention_count: int
    intervention_rate: float       # interventions / chunks_decided
    chunks_decided: int
    per_chunk_latency_ms: list[float]

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        return d


def aggregate(records: Sequence[EpisodeRecord]) -> dict:
    if not records:
        return {}
    n = len(records)
    success = np.array([r.success for r in records], dtype=np.float32)
    collision = np.array([r.collision for r in records], dtype=np.float32)
    near_miss = np.array([(r.near_misses > 0) for r in records], dtype=np.float32)
    rule_viol = np.array([(r.rule_violations > 0) for r in records], dtype=np.float32)
    ttg_ok = np.array([r.time_to_goal_steps for r in records if r.success], dtype=np.float32) if success.any() else np.array([0.0])
    goal_err = np.array([r.goal_pose_error_m for r in records], dtype=np.float32)
    path_len = np.array([r.path_length_m for r in records], dtype=np.float32)
    jerk = np.array([r.max_jerk_mps3 for r in records], dtype=np.float32)
    intervention = np.array([r.intervention_rate for r in records], dtype=np.float32)
    latencies = np.concatenate([np.array(r.per_chunk_latency_ms, dtype=np.float32) for r in records if r.per_chunk_latency_ms]) if any(r.per_chunk_latency_ms for r in records) else np.array([0.0])

    return {
        "n_episodes": n,
        "success_rate": float(success.mean()),
        "success_rate_ci95": _bootstrap_ci(success),
        "collision_rate": float(collision.mean()),
        "collision_rate_ci95": _bootstrap_ci(collision),
        "near_miss_rate": float(near_miss.mean()),
        "near_miss_rate_ci95": _bootstrap_ci(near_miss),
        "rule_violation_rate": float(rule_viol.mean()),
        "rule_violation_rate_ci95": _bootstrap_ci(rule_viol),
        "avg_time_to_goal_steps": float(ttg_ok.mean()) if success.any() else None,
        "avg_goal_pose_error_m": float(goal_err.mean()),
        "avg_path_length_m": float(path_len.mean()),
        "avg_max_jerk_mps3": float(jerk.mean()),
        "intervention_rate": float(intervention.mean()),
        "p50_latency_ms": float(np.percentile(latencies, 50)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
    }


def per_scenario_breakdown(records: Sequence[EpisodeRecord]) -> dict:
    out: dict[str, dict] = {}
    by_type: dict[str, list[EpisodeRecord]] = {}
    for r in records:
        by_type.setdefault(r.scenario_type, []).append(r)
    for st, items in by_type.items():
        n = len(items)
        out[st] = {
            "n": n,
            "success_rate": float(np.mean([r.success for r in items])),
            "collision_rate": float(np.mean([r.collision for r in items])),
            "rule_violation_rate": float(np.mean([(r.rule_violations > 0) for r in items])),
        }
    return out


def _bootstrap_ci(x: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 7) -> tuple[float, float]:
    if len(x) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    n = len(x)
    means = np.empty(n_boot, dtype=np.float32)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = x[idx].mean()
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return (lo, hi)
