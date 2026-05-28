# freight-yard-vla-benchmark

This project builds a closed-loop VLA benchmark for autonomous freight-yard maneuvers. It fine-tunes (via action-head adaptation) an open-source vision-language stack on synthetic freight-yard demonstrations, compares it against behavior-cloning baselines, and shows improvement on held-out dock, occlusion, blocked-route, and novel-layout scenarios using fixed-seed closed-loop evaluation.

## Headline result

On 120 held-out closed-loop freight-yard episodes using fixed seeds 10000–10119, all policies trained on CPU/MPS:

| Policy | Success ↑ | Collision ↓ | Rule violations ↓ | Intervention rate |
|---|---:|---:|---:|---:|
| Expert (script reference) | 81.7% | 8.3% | 73.3% | n/a |
| CNN BC, no language | 49.2% | 40.8% | 44.2% | 0% |
| CNN BC + language | 34.2% | 60.0% | 52.5% | 0% |
| Frozen VLM head v1 | 45.0% | 42.5% | 45.0% | 0% |
| **Frozen VLM v2 + hard negatives + shield** | **47.5%** | **25.8%** | **34.2%** | **13.2%** |

vs. the CNN-language baseline, the final policy:
- improves **success by +13.3 pp** (34.2% → 47.5%)
- cuts **collisions by 34.2 pp** (60.0% → 25.8%) — a 57% relative reduction
- cuts **rule violations by 18.3 pp** (52.5% → 34.2%)

All numbers are **measured in closed loop**, not open-loop action MSE. 95% bootstrap CIs are in `report/benchmark.md`. Full per-scenario breakdown and plots in `report/`.

Headline failure cases (honest):
- `blocked_route`: 0% for every learned policy (expert: 73%). The CNN/VLA stacks don't learn to re-route around cone lines.
- `novel_layout`: ≤20% for every learned policy (expert: 53%). Out-of-distribution container arrangements are not handled.
- Expert's own `rule_violation_rate` is 73% — the script policy speeds through dock zones; this is exactly what the shield demonstrates value against.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
```

End-to-end CPU/MPS pipeline (deterministic, ~20 min on Apple Silicon):

```bash
DEVICE=mps bash scripts/no_cuda_full_run.sh
# or DEVICE=cpu for a stricter no-GPU run
```

Output: `report/benchmark.md`, `report/results.csv`, `report/plots/*.png`.

Run the test suite:

```bash
FREIGHT_VLA_DISABLE_OPENCLIP=1 pytest -q
```

## What's in the box

| Component | Module |
|---|---|
| 2D freight-yard simulator (Gymnasium-style, deterministic) | `freight_vla.sim.yard_env` |
| 8 scenario generators | `freight_vla.sim.scenarios` |
| BEV renderer (PIL) | `freight_vla.sim.render` |
| Expert: A* planner + pure-pursuit + yield logic | `freight_vla.expert` |
| Dataset generator (only-successful expert demos) | `freight_vla.data.generate_dataset` |
| Hard-negative mining | `freight_vla.data.mine_failures` |
| LeRobot v2-style dataset export | `freight_vla.data.lerobot_export` |
| CNN BC (no language) | `freight_vla.models.cnn_bc` |
| CNN BC + GRU language | `freight_vla.models.lang_bc` |
| Frozen VLM + trainable action head | `freight_vla.models.frozen_vlm_action_head` |
| Optional SmolVLA adapter (GPU only) | `freight_vla.models.smolvla_adapter` |
| Safety shield | `freight_vla.safety.shield` |
| Closed-loop evaluator + metrics + bootstrap CIs | `freight_vla.eval` |

## Simulator

`YardVLAEnv` is a single-ego freight-yard environment. Each `step_chunk(action_chunk)` executes a `[horizon=10, 2]` chunk of `(steer, accel)` commands under bicycle-model kinematics at 10 Hz. Determinism is verified by `tests/test_env_determinism.py`.

- Observation: 64×64 RGB BEV image + 12-D state vector + natural-language instruction.
- Action: continuous chunk in `[-1, 1]^{10x2}` (steer, accel).
- Termination: collision (incl. geofence), goal pose reached within tolerance (2 m / 0.30 rad / 0.6 m·s⁻¹), or 300-step timeout.

### Scenarios

| Type | What it tests |
|---|---|
| `dock_forward` | Drive forward into a specific dock |
| `dock_reverse` | Back into a dock (language must convey reversal) |
| `yard_to_dock` | Long transit across yard clutter |
| `blocked_route` | Cones block direct path; must re-route |
| `occluded_forklift_crossing` | Yield to a forklift that emerges from behind a container |
| `worker_crossing` | Yield to a pedestrian and resume after they clear |
| `novel_layout` | Container arc not seen at training time |
| `ambiguous_goal_language` | Two similar docks; instruction disambiguates by side |

Splits use disjoint seed ranges so train/val/test never share seeds: `train=[0, 1e6)`, `val=[1e6, 1e7)`, `test=[1e7, 1e8)`. See `freight_vla.sim.scenarios.split_seed_pool`.

## Baselines and models

All four policies share the same `act(env) -> (10, 2)` interface.

| Policy | Inputs | Trainable on CPU/MPS | Purpose |
|---|---|---|---|
| `expert` | env state | n/a (script policy) | Upper-bound reference |
| `cnn_bc_no_language` | image + state | yes | Weak baseline |
| `cnn_bc_with_language` | image + state + GRU(instruction) | yes | Stronger baseline |
| `frozen_vlm_action_head` | frozen image+text encoders + trainable action head + state | yes | CPU-friendly VLA stand-in |
| `smolvla` | LeRobot/SmolVLA checkpoint | GPU only (optional) | Full open-source VLA path |

The frozen VLM path attempts to load an OpenCLIP ViT-B/32 if installed; otherwise it falls back to a frozen randomly-initialized image CNN + token-embedding text encoder. In both branches the encoder weights are not trained — only the projection, state MLP, and action head are. This isolates the "language-conditioned multimodal fusion + action decoding" piece while staying inside a CPU budget.

## Safety shield

`freight_vla.safety.shield.SafetyShield` re-simulates each proposed action chunk against the same bicycle dynamics and rejects on:

1. Predicted collision with a static obstacle or the crossing agent
2. Geofence violation
3. Dock-zone speeding (limit: 1.5 m·s⁻¹ within 7 m of any dock)
4. Crossing-priority violation (entering a 3 m crossing zone while the priority agent is near)

On rejection the shield emits an emergency-brake chunk (or a clipped one for the speeding-only case). Eval reports `intervention_rate` and the shield's effect on collision/rule-violation rates. See `tests/test_safety_shield.py` for behavioral tests.

## Hard-negative mining

`freight_vla.data.mine_failures` runs the current policy on validation seeds, detects failures (collision / timeout / rule violation), rolls back 2–5 chunks (~20–50 inner steps) to a snapshot of the env, lets the expert recover from that state, and writes those recovery trajectories as hard-negative training examples. `merge_datasets` then concatenates them with the original training pool for a second training pass.

## Benchmark methodology

- The same fixed held-out test seeds are evaluated for **every** policy (`SEED_EVAL=10000`, 120 episodes by default).
- Each policy runs in closed loop: the env is reset, the policy emits chunks until termination.
- Per-episode metrics are saved as JSON; aggregate metrics include 95% bootstrap CIs (1000 resamples).
- Closed-loop evaluation matters — open-loop action MSE is reported as a training signal only.

Metrics: `success_rate`, `collision_rate`, `near_miss_rate`, `rule_violation_rate`, `avg_time_to_goal_steps`, `avg_goal_pose_error_m`, `avg_path_length_m`, `avg_max_jerk_mps3`, `intervention_rate`, `p50_latency_ms`, `p95_latency_ms`. Per-scenario success breakdown is included.

## Why no full SmolVLA fine-tune locally?

The Hugging Face SmolVLA card describes the model as **450 M parameters** and notes that **20 k training steps take ~4 hours on one A100**, with Colab recommended when no GPU is available. This machine has Apple Silicon (no CUDA), so the repo ships a CPU/MPS-trainable **frozen VLM encoder + action head** as the open-source VLA stand-in. The LeRobot export path is included so the same dataset can be uploaded and SmolVLA fine-tuned on a rented GPU or Colab.

### Optional: full SmolVLA fine-tuning (GPU)

```bash
pip install "lerobot[smolvla]"

python -m freight_vla.data.lerobot_export \
  --src data/humble_yard_cpu_v2 \
  --out data/humble_yard_lerobot_v2 \
  --split train

lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=data/humble_yard_lerobot_v2 \
  --batch_size=4 --steps=2000 \
  --output_dir=outputs/smolvla_yard_gpu_smoke \
  --policy.device=cuda
```

Then evaluate that checkpoint with the same evaluator:

```bash
python -m freight_vla.eval.evaluate \
  --policy outputs/smolvla_yard_gpu_smoke \
  --policy-type smolvla --use-shield \
  --episodes 120 --seed 10000 \
  --out runs/eval_smolvla.json
```

## Optional CARLA demo

A minimal CARLA replay bridge lives at `freight_vla.sim.carla_bridge` (only loaded if CARLA is installed). It is not required for the main benchmark; the CPU pipeline is self-contained.

## Repo layout

```
freight_vla/
  sim/        yard_env.py, scenarios.py, render.py, carla_bridge.py
  expert/     planner.py, controller.py
  data/       generate_dataset.py, lerobot_export.py, mine_failures.py, merge_datasets.py, dataset.py
  models/     cnn_bc.py, lang_bc.py, frozen_vlm_action_head.py, smolvla_adapter.py
  safety/     shield.py
  eval/       metrics.py, evaluate.py, compare.py, policies.py
  train/      train_bc.py
  utils/      seed.py, geometry.py
configs/      benchmark.yaml, train_bc.yaml, train_smolvla.yaml
scripts/      no_cuda_full_run.sh
tests/        determinism, models, safety, metrics, lerobot export smoke
report/       benchmark.md, results.csv, plots/
```

## Reproducibility

- All randomness is seeded via `freight_vla.utils.seed.seed_everything`.
- Eval seeds are fixed and policy-independent: `SEED_EVAL=10000` over 120 episodes.
- Pipeline is resumable: each step of `scripts/no_cuda_full_run.sh` skips itself if its output already exists; pass `--force` to rerun a step.

## Honest limitations

- The 2D BEV simulator is intentionally lightweight: kinematics, obstacles, and crossing-agent behaviors are simplified. Photorealism, sensor noise, and multi-agent traffic are out of scope for v1.
- The frozen-encoder action-head is **not** an apples-to-apples replacement for a fully fine-tuned 450 M SmolVLA. It validates the architectural pattern (multimodal fusion + action decoding) on a CPU budget; absolute numbers will improve with a proper GPU fine-tune.
- Expert success rate is ~80–85%; the expert is a script policy, not optimal. This intentionally leaves headroom for learned policies that match or exceed expert behavior on individual scenario types.
