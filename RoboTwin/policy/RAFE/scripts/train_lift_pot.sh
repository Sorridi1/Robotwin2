#!/bin/bash
set -euo pipefail

config_name=reinflow_rl_pointcloud_robotwin2_lift_pot
if [[ "${1:-}" == "--trial" ]]; then
    config_name="${config_name}_trial"
    shift
fi

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo "Usage: bash scripts/train_lift_pot.sh [--trial] [addition=rafe-pot] [seed=0] [gpu=0] [Hydra overrides...]"
    echo "Environment: PYTHON_BIN, RAFE_OUTPUT_ROOT, RAFE_RUN_DIR, RAFE_PRETRAINED_CHECKPOINT, TRAIN, EVAL"
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RAFE_OUTPUT_ROOT="${RAFE_OUTPUT_ROOT:-/media/Elements1/ljj/ManiFlow/outputs}"
checkpoint="${RAFE_PRETRAINED_CHECKPOINT:-${RAFE_OUTPUT_ROOT}/lift_pot-maniflow_pointcloud_policy_robotwin2-baseline_1116_seed0/checkpoints/latest.ckpt}"
addition="${1:-rafe-pot}"
seed="${2:-0}"
gpu="${3:-0}"
extra_overrides=("${@:4}")

# Explicit defaults align periodic and standalone evaluation for this task.
export EVAL_SCENE_SELECTION="${EVAL_SCENE_SELECTION:-expert}"
export EVAL_SCENE_SEED_FILE="${EVAL_SCENE_SEED_FILE:-${RAFE_OUTPUT_ROOT}/eval_scene_seeds.json}"
export EVAL_BASELINE_CHECKPOINT="${EVAL_BASELINE_CHECKPOINT:-${checkpoint}}"

exec bash "${SCRIPT_DIR}/train_rl_policy.sh" \
    "${config_name}" \
    lift_pot demo_messy_ur5 50 "${addition}" "${seed}" "${gpu}" \
    "${checkpoint}" demo_messy_ur5 "${extra_overrides[@]}"
