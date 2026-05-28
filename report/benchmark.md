# Freight-Yard VLA Benchmark

All policies evaluated closed-loop on the same 120 held-out seeds (base seed 10000). 95% bootstrap CIs over episodes.

| Policy | Success ↑ | Collision ↓ | Near-miss ↓ | Rule violations ↓ | Avg time-to-goal | Intervention rate | p95 latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| expert | 81.7% [75.0, 88.3] | 8.3% [3.3, 13.3] | 10.0% | 73.3% [65.8, 80.9] | 211 steps | 0.0% | 0.13 |
| CNN BC, no lang | 49.2% [40.8, 58.3] | 40.8% [31.7, 49.2] | 45.8% | 44.2% [35.8, 54.2] | 197 steps | 0.0% | 5.09 |
| CNN BC + lang | 34.2% [25.8, 42.5] | 60.0% [51.7, 69.2] | 41.7% | 52.5% [43.3, 61.7] | 175 steps | 0.0% | 4.54 |
| Frozen VLM head v1 | 45.0% [37.5, 54.2] | 42.5% [33.3, 50.0] | 50.0% | 45.0% [36.7, 54.2] | 198 steps | 0.0% | 4.34 |
| Frozen VLM v2 + hardneg + shield | 47.5% [39.2, 55.9] | 25.8% [19.1, 34.2] | 46.7% | 34.2% [26.7, 42.5] | 216 steps | 13.2% | 4.11 |

## Per-scenario success

| Policy | ambiguous_goal_language | blocked_route | dock_forward | dock_reverse | novel_layout | occluded_forklift_crossing | worker_crossing | yard_to_dock |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| expert | 87% | 73% | 87% | 100% | 53% | 100% | 73% | 80% |
| CNN BC, no lang | 73% | 13% | 60% | 93% | 20% | 60% | 40% | 33% |
| CNN BC + lang | 53% | 0% | 33% | 87% | 0% | 40% | 40% | 20% |
| Frozen VLM head v1 | 47% | 0% | 73% | 100% | 7% | 53% | 47% | 33% |
| Frozen VLM v2 + hardneg + shield | 60% | 0% | 73% | 87% | 13% | 60% | 40% | 47% |

## Improvement summary
- Success vs **CNN BC + lang**: +13.3 pp
- Collision vs **CNN BC + lang**: -34.2 pp
- Rule violation vs **CNN BC + lang**: -18.3 pp

Plots: `report/plots/success_rate.png`, `collision_rate.png`, `rule_violations.png`, `per_scenario_success.png`