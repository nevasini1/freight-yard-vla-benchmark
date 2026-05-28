#!/usr/bin/env bash
# Generate the default CPU-friendly dataset (300/50/100 episodes).
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -z "${VIRTUAL_ENV:-}" && -f ".venv/bin/activate" ]] && source .venv/bin/activate

python -m freight_vla.data.generate_dataset \
  --out data/humble_yard_cpu_v1 \
  --train-episodes "${TRAIN_EPS:-300}" \
  --val-episodes "${VAL_EPS:-50}" \
  --test-episodes "${TEST_EPS:-100}" \
  --seed "${SEED_DATA:-0}" \
  --image-size "${IMG:-64}"
