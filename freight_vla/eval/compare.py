"""Generate the comparison report from a set of eval JSONs.

Produces:
    report/benchmark.md
    report/results.csv
    report/plots/success_rate.png
    report/plots/collision_rate.png
    report/plots/rule_violations.png
    report/plots/per_scenario_success.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _ci_to_pmstr(mean: float, ci: tuple[float, float]) -> str:
    lo, hi = ci
    return f"{mean*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", type=str, default="report")
    args = p.parse_args()
    out_dir = Path(args.out)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)

    runs = []
    for path in args.runs:
        runs.append(json.loads(Path(path).read_text()))

    # ---- Aggregate table -------------------------------------------------
    rows = []
    for r in runs:
        a = r["aggregate"]
        rows.append({
            "policy": r["name"],
            "success_rate": a["success_rate"],
            "success_rate_ci_lo": a["success_rate_ci95"][0],
            "success_rate_ci_hi": a["success_rate_ci95"][1],
            "collision_rate": a["collision_rate"],
            "collision_rate_ci_lo": a["collision_rate_ci95"][0],
            "collision_rate_ci_hi": a["collision_rate_ci95"][1],
            "near_miss_rate": a["near_miss_rate"],
            "rule_violation_rate": a["rule_violation_rate"],
            "rule_violation_rate_ci_lo": a["rule_violation_rate_ci95"][0],
            "rule_violation_rate_ci_hi": a["rule_violation_rate_ci95"][1],
            "avg_time_to_goal_steps": a["avg_time_to_goal_steps"],
            "avg_goal_pose_error_m": a["avg_goal_pose_error_m"],
            "avg_max_jerk_mps3": a["avg_max_jerk_mps3"],
            "intervention_rate": a["intervention_rate"],
            "p50_latency_ms": a["p50_latency_ms"],
            "p95_latency_ms": a["p95_latency_ms"],
            "n_episodes": a["n_episodes"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "results.csv", index=False)

    # ---- Plots ----------------------------------------------------------
    _bar_with_ci(df, "success_rate", "Success rate (held-out, closed loop)", "success_rate.png", out_dir, higher_is_better=True)
    _bar_with_ci(df, "collision_rate", "Collision rate", "collision_rate.png", out_dir, higher_is_better=False)
    _bar_with_ci(df, "rule_violation_rate", "Rule-violation rate", "rule_violations.png", out_dir, higher_is_better=False)

    # Per-scenario success.
    per_scen_data: dict[str, dict[str, float]] = {}
    for r in runs:
        for st, vals in r["per_scenario"].items():
            per_scen_data.setdefault(st, {})[r["name"]] = vals["success_rate"]
    _per_scenario_plot(per_scen_data, out_dir / "plots" / "per_scenario_success.png")

    # ---- Markdown table -------------------------------------------------
    md_lines = []
    md_lines.append("# Freight-Yard VLA Benchmark")
    md_lines.append("")
    n = runs[0]["aggregate"]["n_episodes"]
    base_seed = runs[0].get("base_seed", "")
    md_lines.append(f"All policies evaluated closed-loop on the same {n} held-out seeds "
                    f"(base seed {base_seed}). 95% bootstrap CIs over episodes.")
    md_lines.append("")
    md_lines.append("| Policy | Success ↑ | Collision ↓ | Near-miss ↓ | Rule violations ↓ | Avg time-to-goal | Intervention rate | p95 latency (ms) |")
    md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in runs:
        a = r["aggregate"]
        ttg = f"{a['avg_time_to_goal_steps']:.0f}" if a["avg_time_to_goal_steps"] is not None else "n/a"
        md_lines.append(
            f"| {r['name']} | {_ci_to_pmstr(a['success_rate'], a['success_rate_ci95'])} "
            f"| {_ci_to_pmstr(a['collision_rate'], a['collision_rate_ci95'])} "
            f"| {a['near_miss_rate']*100:.1f}% "
            f"| {_ci_to_pmstr(a['rule_violation_rate'], a['rule_violation_rate_ci95'])} "
            f"| {ttg} steps "
            f"| {a['intervention_rate']*100:.1f}% "
            f"| {a['p95_latency_ms']:.2f} |"
        )
    md_lines.append("")
    md_lines.append("## Per-scenario success")
    md_lines.append("")
    all_scens = sorted({s for r in runs for s in r["per_scenario"]})
    md_lines.append("| Policy | " + " | ".join(all_scens) + " |")
    md_lines.append("|---|" + "---:|" * len(all_scens))
    for r in runs:
        ps = r["per_scenario"]
        cells = [f"{ps.get(s, {}).get('success_rate', 0.0)*100:.0f}%" for s in all_scens]
        md_lines.append(f"| {r['name']} | " + " | ".join(cells) + " |")
    md_lines.append("")
    md_lines.append("## Improvement summary")
    # Pick a "best non-shield baseline" and the last policy for delta.
    baseline_name = None
    for r in runs:
        if r["policy_type"] == "cnn_bc_with_language":
            baseline_name = r["name"]
            break
    final = runs[-1]
    if baseline_name:
        b = next(r for r in runs if r["name"] == baseline_name)
        d_succ = (final["aggregate"]["success_rate"] - b["aggregate"]["success_rate"]) * 100
        d_coll = (final["aggregate"]["collision_rate"] - b["aggregate"]["collision_rate"]) * 100
        d_rule = (final["aggregate"]["rule_violation_rate"] - b["aggregate"]["rule_violation_rate"]) * 100
        md_lines.append(f"- Success vs **{baseline_name}**: {d_succ:+.1f} pp")
        md_lines.append(f"- Collision vs **{baseline_name}**: {d_coll:+.1f} pp")
        md_lines.append(f"- Rule violation vs **{baseline_name}**: {d_rule:+.1f} pp")
    md_lines.append("")
    md_lines.append("Plots: `report/plots/success_rate.png`, `collision_rate.png`, `rule_violations.png`, `per_scenario_success.png`")

    (out_dir / "benchmark.md").write_text("\n".join(md_lines))
    print(f"Wrote {out_dir/'benchmark.md'} and {out_dir/'results.csv'}")


def _bar_with_ci(df: pd.DataFrame, metric: str, title: str, fname: str, out_dir: Path, higher_is_better: bool):
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(df) + 3), 4))
    x = np.arange(len(df))
    means = df[metric].values
    lo = df.get(metric + "_ci_lo", pd.Series(np.full(len(df), np.nan))).values
    hi = df.get(metric + "_ci_hi", pd.Series(np.full(len(df), np.nan))).values
    yerr = None
    if not np.isnan(lo).all():
        yerr = np.vstack([means - lo, hi - means])
    color = "tab:green" if higher_is_better else "tab:red"
    ax.bar(x, means * 100, yerr=(yerr * 100 if yerr is not None else None), capsize=4, color=color, alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(df["policy"].tolist(), rotation=20, ha="right")
    ax.set_ylabel("%")
    ax.set_title(title)
    ax.set_ylim(0, max(5, (means * 100).max() * 1.3 + 5))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "plots" / fname, dpi=120)
    plt.close(fig)


def _per_scenario_plot(per_scen_data: dict[str, dict[str, float]], out_path: Path):
    scens = sorted(per_scen_data.keys())
    policies = sorted({p for d in per_scen_data.values() for p in d.keys()})
    width = 0.8 / max(len(policies), 1)
    x = np.arange(len(scens))
    fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(scens) + 3), 4.5))
    for i, pol in enumerate(policies):
        vals = [per_scen_data[s].get(pol, 0.0) * 100 for s in scens]
        ax.bar(x + i * width, vals, width=width, label=pol)
    ax.set_xticks(x + width * (len(policies) - 1) / 2)
    ax.set_xticklabels(scens, rotation=25, ha="right")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Per-scenario success")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
