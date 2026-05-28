import numpy as np
from freight_vla.eval.metrics import EpisodeRecord, aggregate, per_scenario_breakdown


def _make(success: bool, collision: bool = False, rule_violations: int = 0, scenario: str = "dock_forward") -> EpisodeRecord:
    return EpisodeRecord(
        seed=0, scenario_type=scenario, instruction="x",
        success=success, collision=collision, timeout=(not success and not collision),
        rule_violations=rule_violations, near_misses=0,
        time_to_goal_steps=100 if success else 0,
        goal_pose_error_m=0.2 if success else 5.0,
        goal_yaw_error_rad=0.1, path_length_m=20.0, max_jerk_mps3=1.0,
        intervention_count=0, intervention_rate=0.0, chunks_decided=10,
        per_chunk_latency_ms=[1.0, 1.5, 2.0],
    )


def test_aggregate_basic_rates():
    recs = [_make(True), _make(True), _make(False, collision=True), _make(False)]
    agg = aggregate(recs)
    assert agg["n_episodes"] == 4
    assert abs(agg["success_rate"] - 0.5) < 1e-6
    assert abs(agg["collision_rate"] - 0.25) < 1e-6
    assert agg["p50_latency_ms"] > 0
    assert len(agg["success_rate_ci95"]) == 2


def test_per_scenario_breakdown():
    recs = [
        _make(True, scenario="dock_forward"),
        _make(False, collision=True, scenario="dock_forward"),
        _make(True, scenario="worker_crossing"),
    ]
    bd = per_scenario_breakdown(recs)
    assert bd["dock_forward"]["n"] == 2
    assert abs(bd["dock_forward"]["success_rate"] - 0.5) < 1e-6
    assert abs(bd["worker_crossing"]["success_rate"] - 1.0) < 1e-6
