#!/usr/bin/env bash
# End-to-end no-CUDA pipeline.
#   - Generate small dataset
#   - Train CNN-no-lang, CNN-lang, Frozen-VLM-head v1
#   - Mine failures from v1
#   - Merge and train v2 (hard negatives)
#   - Eval all policies on the SAME held-out test seeds
#   - Build report
#
# Resumable: each step skips itself if its output directory already exists,
# unless --force is passed.

set -euo pipefail
cd "$(dirname "$0")/.."

# Activate the project venv if it exists and we're not already inside one.
if [[ -z "${VIRTUAL_ENV:-}" && -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

DEVICE="${DEVICE:-cpu}"          # set DEVICE=mps to use Apple Silicon GPU
TRAIN_EPS="${TRAIN_EPS:-300}"
VAL_EPS="${VAL_EPS:-50}"
TEST_EPS="${TEST_EPS:-100}"
IMG="${IMG:-64}"
BATCH="${BATCH:-16}"
EPOCHS="${EPOCHS:-15}"
SEED_DATA="${SEED_DATA:-0}"
SEED_EVAL="${SEED_EVAL:-10000}"
SEED_MINE="${SEED_MINE:-20000}"
EVAL_EPS="${EVAL_EPS:-100}"
HARDNEG_EPS="${HARDNEG_EPS:-60}"
FORCE=0
for arg in "$@"; do [[ "$arg" == "--force" ]] && FORCE=1; done

# Disable OpenCLIP download by default for offline reproducibility.
export FREIGHT_VLA_DISABLE_OPENCLIP="${FREIGHT_VLA_DISABLE_OPENCLIP:-1}"
export PYTHONPATH="${PYTHONPATH:-.}"

DATA_V1="data/humble_yard_cpu_v1"
DATA_HARDNEG="data/humble_yard_cpu_hardneg"
DATA_V2="data/humble_yard_cpu_v2"

ckpt_cnn="outputs/cpu_cnn_no_language"
ckpt_lang="outputs/cpu_cnn_with_language"
ckpt_vlm_v1="outputs/cpu_frozen_vlm_head_v1"
ckpt_vlm_v2="outputs/cpu_frozen_vlm_head_v2_hardneg"

step() { printf "\n\033[1;36m== %s ==\033[0m\n" "$1"; }
should_skip() { [[ -e "$1" && "$FORCE" -eq 0 ]] && return 0 || return 1; }

step "01 generate dataset v1"
if should_skip "$DATA_V1/meta.json"; then
  echo "skip (exists)"
else
  python -m freight_vla.data.generate_dataset \
    --out "$DATA_V1" \
    --train-episodes "$TRAIN_EPS" --val-episodes "$VAL_EPS" --test-episodes "$TEST_EPS" \
    --seed "$SEED_DATA" --image-size "$IMG"
fi

step "02a train cnn_bc_no_language"
if should_skip "$ckpt_cnn/best.pt"; then echo "skip"; else
  python -m freight_vla.train.train_bc --dataset "$DATA_V1" \
    --model cnn_bc_no_language --out "$ckpt_cnn" \
    --device "$DEVICE" --batch-size "$BATCH" --epochs "$EPOCHS" --num-workers 0
fi

step "02b train cnn_bc_with_language"
if should_skip "$ckpt_lang/best.pt"; then echo "skip"; else
  python -m freight_vla.train.train_bc --dataset "$DATA_V1" \
    --model cnn_bc_with_language --out "$ckpt_lang" \
    --device "$DEVICE" --batch-size "$BATCH" --epochs "$EPOCHS" --num-workers 0
fi

step "03 train frozen_vlm_action_head v1"
if should_skip "$ckpt_vlm_v1/best.pt"; then echo "skip"; else
  python -m freight_vla.train.train_bc --dataset "$DATA_V1" \
    --model frozen_vlm_action_head --out "$ckpt_vlm_v1" \
    --device "$DEVICE" --batch-size "$BATCH" --epochs "$EPOCHS" --num-workers 0
fi

step "04 mine failures from v1"
if should_skip "$DATA_HARDNEG/meta.json"; then echo "skip"; else
  python -m freight_vla.data.mine_failures \
    --policy "$ckpt_vlm_v1/best.pt" --policy-type frozen_vlm_action_head \
    --dataset "$DATA_V1" --split val --out "$DATA_HARDNEG" \
    --episodes "$HARDNEG_EPS" --seed "$SEED_MINE" --device "$DEVICE"
fi

step "05 merge v1 + hard negatives -> v2"
if should_skip "$DATA_V2/meta.json"; then echo "skip"; else
  python -m freight_vla.data.merge_datasets --a "$DATA_V1" --b "$DATA_HARDNEG" --out "$DATA_V2"
fi

step "06 train frozen_vlm_action_head v2 (hardneg)"
if should_skip "$ckpt_vlm_v2/best.pt"; then echo "skip"; else
  python -m freight_vla.train.train_bc --dataset "$DATA_V2" \
    --model frozen_vlm_action_head --out "$ckpt_vlm_v2" \
    --device "$DEVICE" --batch-size "$BATCH" --epochs "$EPOCHS" --num-workers 0
fi

mkdir -p runs

step "07 eval expert"
python -m freight_vla.eval.evaluate --policy expert --policy-type expert \
  --episodes "$EVAL_EPS" --seed "$SEED_EVAL" \
  --out runs/eval_expert.json --device "$DEVICE" --name expert

step "07 eval cnn_bc_no_language"
python -m freight_vla.eval.evaluate --policy "$ckpt_cnn/best.pt" --policy-type cnn_bc_no_language \
  --episodes "$EVAL_EPS" --seed "$SEED_EVAL" \
  --out runs/eval_cnn_no_lang.json --device "$DEVICE" --name "CNN BC, no lang"

step "07 eval cnn_bc_with_language"
python -m freight_vla.eval.evaluate --policy "$ckpt_lang/best.pt" --policy-type cnn_bc_with_language \
  --episodes "$EVAL_EPS" --seed "$SEED_EVAL" \
  --out runs/eval_cnn_lang.json --device "$DEVICE" --name "CNN BC + lang"

step "07 eval frozen_vlm_action_head v1"
python -m freight_vla.eval.evaluate --policy "$ckpt_vlm_v1/best.pt" --policy-type frozen_vlm_action_head \
  --episodes "$EVAL_EPS" --seed "$SEED_EVAL" \
  --out runs/eval_vlm_v1.json --device "$DEVICE" --name "Frozen VLM head v1"

step "07 eval frozen_vlm_action_head v2 + shield"
python -m freight_vla.eval.evaluate --policy "$ckpt_vlm_v2/best.pt" --policy-type frozen_vlm_action_head \
  --use-shield --episodes "$EVAL_EPS" --seed "$SEED_EVAL" \
  --out runs/eval_vlm_v2_shield.json --device "$DEVICE" --name "Frozen VLM v2 + hardneg + shield"

step "08 compare + report"
python -m freight_vla.eval.compare \
  --runs runs/eval_expert.json runs/eval_cnn_no_lang.json runs/eval_cnn_lang.json runs/eval_vlm_v1.json runs/eval_vlm_v2_shield.json \
  --out report

echo
echo "Done. See report/benchmark.md"
