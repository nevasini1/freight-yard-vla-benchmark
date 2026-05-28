# Project: freight-yard-vla-benchmark

A closed-loop VLA proof-of-work for autonomous freight robotics.

## Goal

Policies receive:
- visual observation: BEV image of a freight yard
- vehicle state: x, y, yaw, speed, goal info, obstacle distances
- natural-language instruction (e.g. "Back into dock 3 and yield to crossing forklift")

and output:
- short-horizon continuous action chunk: steering and acceleration for the next N=10 steps

The benchmark compares:
1. CNN/state behavior cloning
2. CNN/state/language behavior cloning
3. Frozen open-source VLM + trainable action head (CPU-trainable VLA stand-in)
4. Same + hard negatives + safety shield
5. (Optional) Full SmolVLA fine-tuning via LeRobot export — GPU only

## No-CUDA training plan

The local machine is a Mac with MPS but no CUDA. We do NOT full fine-tune the 450M SmolVLA model locally.

Instead:
1. Lightweight 2D freight-yard simulator (deterministic).
2. Expert demonstrations (A*-like planner + pure-pursuit).
3. CPU-trainable CNN behavior cloning baselines.
4. Frozen open-source vision/language encoder + trainable action head.
5. Hard-negative mining.
6. Safety shield.
7. Closed-loop benchmark proving improvement.

All training must support `--device cpu|mps|auto`. Defaults:
- image_size: 64
- batch_size: 16 (CNN) / 4 (frozen-VLM)
- num_workers: 0
- train episodes: 300 / val 50 / test 100

## Rules

- No fake metrics. Every benchmark result must come from running fixed held-out seeds.
- Same held-out seeds for every policy.
- Bootstrap 95% confidence intervals over episodes.
- All CLIs runnable with `python -m`.
- Save eval outputs as JSON and CSV.
- Produce `report/benchmark.md` and `report/plots/*.png`.
- Lightweight 2D simulator in v1. Optional CARLA bridge only after benchmark works.
- LeRobot export path included; full SmolVLA fine-tune doc'd as Colab/GPU optional.
- pytest tests for simulator determinism, metrics, safety shield behavior.
