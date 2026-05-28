#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -z "${VIRTUAL_ENV:-}" && -f ".venv/bin/activate" ]] && source .venv/bin/activate
python -m freight_vla.eval.compare \
  --runs runs/eval_expert.json runs/eval_cnn_no_lang.json runs/eval_cnn_lang.json runs/eval_vlm_v1.json runs/eval_vlm_v2_shield.json \
  --out report
