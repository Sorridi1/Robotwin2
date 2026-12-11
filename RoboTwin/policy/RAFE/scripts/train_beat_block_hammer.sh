#!/bin/bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo "Usage: bash scripts/train_beat_block_hammer.sh [addition=rafe-hammer] [seed=0] [gpu=0] [Hydra overrides...]"
    echo "Environment: PYTHON_BIN, RAFE_OUTPUT_ROOT, RAFE_RUN_DIR, RAFE_PRETRAINED_CHECKPOINT, TRAIN, EVAL"
    echo "Example: bash scripts/train_beat_block_hammer.sh rafe-hammer 0 0 logging.mode=disabled"
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RAFE_OUTPUT_ROOT="${RAFE_OUTPUT_ROOT:-/media/Elements1/ljj/ManiFlow/outputs}"
checkpoint="${RAFE_PRETRAINED_CHECKPOINT:-${RAFE_OUTPUT_ROOT}/beat_block_hammer-maniflow_pointcloud_policy_robotwin2-baseline_1031_seed0/checkpoints/latest.ckpt}"
addition="${1:-rafe-hammer}"
seed="${2:-0}"
gpu="${3:-0}"
extra_overrides=("${@:4}")

# The generic launcher's standalone evaluation reads deploy_policy.yml. Supply
# this task's cohort explicitly so both periodic and standalone evaluation agree.
export EVAL_SCENE_SELECTION="${EVAL_SCENE_SELECTION:-expert}"
export EVAL_SCENE_SEED_FILE="${EVAL_SCENE_SEED_FILE:-${RAFE_OUTPUT_ROOT}/eval_scene_seeds_fixedlight_1030.json}"
export EVAL_BASELINE_CHECKPOINT="${EVAL_BASELINE_CHECKPOINT:-${checkpoint}}"

exec bash "${SCRIPT_DIR}/train_rl_policy.sh" \
    reinflow_rl_pointcloud_robotwin2_beat_block_hammer \
    beat_block_hammer demo_messy_ur5 50 "${addition}" "${seed}" "${gpu}" \
    "${checkpoint}" demo_messy_ur5 "${extra_overrides[@]}"
