#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 3 ]; then
  echo "Usage: bash eval.sh CHECKPOINT TASK TASK_CONFIG [EVAL_SEED=0] [GPU_ID=0|visible] [--override value ...]" >&2
  exit 2
fi
export TMPDIR="${TMPDIR:-/media/Elements1/ljj/.cache/tmp}"
export TEMP="${TEMP:-/media/Elements1/ljj/.cache/tmp}"
export TMP="${TMP:-/media/Elements1/ljj/.cache/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/media/Elements1/ljj/.cache}"
export HF_HOME="${HF_HOME:-/media/Elements1/ljj/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-/media/Elements1/ljj/.cache/torch}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/media/Elements1/ljj/.cache/torch_extensions}"
export WANDB_DIR="${WANDB_DIR:-/media/Elements1/ljj/.cache/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-/media/Elements1/ljj/.cache/wandb}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
mkdir -p "$TMPDIR" "$HF_HOME" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$WANDB_DIR"

RAFE_FPOPP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBOTWIN_DIR="$(cd "${RAFE_FPOPP_DIR}/../.." && pwd)"
checkpoint_path="$(realpath "$1")"
task_name="$2"
task_config="$3"
eval_seed="${4:-0}"
gpu_id="${5:-0}"
if [ "$#" -ge 5 ]; then shift 5; else set --; fi
if [ "${gpu_id}" != visible ]; then export CUDA_VISIBLE_DEVICES="${gpu_id}"; fi
export PYTHONPATH="${RAFE_FPOPP_DIR}:${ROBOTWIN_DIR}/policy/ManiFlow/ManiFlow:${ROBOTWIN_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-${ROBOTWIN_DIR}/policy/RAFE/scripts/nvidia_icd.json}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export CUROBO_TORCH_COMPILE="${CUROBO_TORCH_COMPILE:-0}"
export CUROBO_TORCH_COMPILE_DISABLE="${CUROBO_TORCH_COMPILE_DISABLE:-1}"
cd "${ROBOTWIN_DIR}"
exec "${PYTHON_BIN:-/opt/shared/Prog/anaconda3/envs/maniflow/bin/python}" script/eval_policy.py \
  --config policy/RAFE_FPOpp/deploy_policy.yml \
  --overrides --policy_name RAFE_FPOpp --checkpoint_path "${checkpoint_path}" \
  --task_name "${task_name}" --task_config "${task_config}" --ckpt_setting "${task_config}" \
  --seed "${eval_seed}" "$@"
