#!/usr/bin/env bash
# Optional GPU path. Trains SmolVLA via lerobot-train on the exported dataset.
# Requires CUDA + `pip install "lerobot[smolvla]"`.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -z "${VIRTUAL_ENV:-}" && -f ".venv/bin/activate" ]] && source .venv/bin/activate

if ! command -v lerobot-train >/dev/null; then
  echo "lerobot-train not found. Install with: pip install \"lerobot[smolvla]\""; exit 2
fi

python -m freight_vla.data.lerobot_export \
  --src "${DATA:-data/humble_yard_cpu_v2}" \
  --out "${LE_OUT:-data/humble_yard_lerobot_v2}" \
  --split train

lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id="${LE_OUT:-data/humble_yard_lerobot_v2}" \
  --batch_size="${BATCH:-4}" --steps="${STEPS:-2000}" \
  --output_dir="${OUT:-outputs/smolvla_yard_gpu_smoke}" \
  --policy.device=cuda
