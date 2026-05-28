#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -z "${VIRTUAL_ENV:-}" && -f ".venv/bin/activate" ]] && source .venv/bin/activate
DEVICE="${DEVICE:-cpu}"
EVAL_EPS="${EVAL_EPS:-100}"
SEED_EVAL="${SEED_EVAL:-10000}"
mkdir -p runs

python -m freight_vla.eval.evaluate --policy expert --policy-type expert \
  --episodes "$EVAL_EPS" --seed "$SEED_EVAL" --out runs/eval_expert.json --device "$DEVICE" --name expert
python -m freight_vla.eval.evaluate --policy outputs/cpu_cnn_no_language/best.pt --policy-type cnn_bc_no_language \
  --episodes "$EVAL_EPS" --seed "$SEED_EVAL" --out runs/eval_cnn_no_lang.json --device "$DEVICE" --name "CNN BC, no lang"
python -m freight_vla.eval.evaluate --policy outputs/cpu_cnn_with_language/best.pt --policy-type cnn_bc_with_language \
  --episodes "$EVAL_EPS" --seed "$SEED_EVAL" --out runs/eval_cnn_lang.json --device "$DEVICE" --name "CNN BC + lang"
python -m freight_vla.eval.evaluate --policy outputs/cpu_frozen_vlm_head_v1/best.pt --policy-type frozen_vlm_action_head \
  --episodes "$EVAL_EPS" --seed "$SEED_EVAL" --out runs/eval_vlm_v1.json --device "$DEVICE" --name "Frozen VLM head v1"
python -m freight_vla.eval.evaluate --policy outputs/cpu_frozen_vlm_head_v2_hardneg/best.pt --policy-type frozen_vlm_action_head \
  --use-shield --episodes "$EVAL_EPS" --seed "$SEED_EVAL" --out runs/eval_vlm_v2_shield.json --device "$DEVICE" --name "Frozen VLM v2 + hardneg + shield"
