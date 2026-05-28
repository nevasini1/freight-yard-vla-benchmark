#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -z "${VIRTUAL_ENV:-}" && -f ".venv/bin/activate" ]] && source .venv/bin/activate
DEVICE="${DEVICE:-cpu}"
DATA="${DATA:-data/humble_yard_cpu_v1}"

python -m freight_vla.train.train_bc --dataset "$DATA" \
  --model cnn_bc_no_language --out outputs/cpu_cnn_no_language \
  --device "$DEVICE" --batch-size "${BATCH:-16}" --epochs "${EPOCHS:-15}" --num-workers 0

python -m freight_vla.train.train_bc --dataset "$DATA" \
  --model cnn_bc_with_language --out outputs/cpu_cnn_with_language \
  --device "$DEVICE" --batch-size "${BATCH:-16}" --epochs "${EPOCHS:-15}" --num-workers 0
