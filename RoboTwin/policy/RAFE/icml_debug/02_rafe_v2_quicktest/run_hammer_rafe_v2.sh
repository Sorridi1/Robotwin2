#!/bin/bash
set -eo pipefail

# Usage:
#   bash run_hammer_rafe_v2.sh [gpu_id=2] [seed=0] [addition=rafe_v2_sf008_const015] [extra Hydra overrides...]

GPU_ID="${1:-2}"
SEED="${2:-0}"
ADDITION="${3:-rafe_v2_sf008_const015}"
EXTRA_OVERRIDES=("${@:4}")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAFE_ROOT="/home/ljj/code/Robotwin2/RoboTwin/policy/RAFE"
PYTHON_BIN="${PYTHON_BIN:-/opt/shared/Prog/anaconda3/envs/maniflow/bin/python}"

export RAFE_OUTPUT_ROOT="${RAFE_OUTPUT_ROOT:-/media/Elements1/ljj/ManiFlow/outputs}"
export RAFE_V2_TIME_SCALE="${RAFE_V2_TIME_SCALE:-1000.0}"
export RAFE_V2_SIGMA_FLOOR="${RAFE_V2_SIGMA_FLOOR:-0.008}"
export VK_ICD_FILENAMES="${RAFE_ROOT}/scripts/nvidia_icd.json"
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export CUROBO_TORCH_COMPILE=0
export CUROBO_TORCH_COMPILE_DISABLE=1

ALG_NAME="reinflow_rl_pointcloud_robotwin2_beat_block_hammer"
TASK_NAME="beat_block_hammer"
SETTING="demo_messy_ur5"
EXP_NAME="${TASK_NAME}-${ALG_NAME}-${ADDITION}"
RUN_DIR="${RAFE_OUTPUT_ROOT}/icml_v2/${EXP_NAME}_seed${SEED}"
PRETRAINED="${RAFE_OUTPUT_ROOT}/beat_block_hammer-maniflow_pointcloud_policy_robotwin2-baseline_1031_seed0/checkpoints/latest.ckpt"
DATASET="/media/Elements1/ljj/ManiFlow/data/dataset/beat_block_hammer-demo_messy_ur5-50.zarr"

echo "=== RAFE v2 Quicktest: ${TASK_NAME} ==="
echo "GPU=${GPU_ID} SEED=${SEED} TIME_SCALE=${RAFE_V2_TIME_SCALE} SIGMA_FLOOR=${RAFE_V2_SIGMA_FLOOR}"
echo "RUN_DIR=${RUN_DIR}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/train_rafe_v2.py" \
    --config-name="${ALG_NAME}.yaml" \
    task_name="${TASK_NAME}" \
    task_config="${SETTING}" \
    setting="${SETTING}" \
    expert_data_num=50 \
    exp_name="${EXP_NAME}" \
    training.seed="${SEED}" \
    training.device="cuda:0" \
    "hydra.run.dir='${RUN_DIR}'" \
    "rl.pretrained_checkpoint_path='${PRETRAINED}'" \
    "rl.noise_guidance.dataset_path='${DATASET}'" \
    rl.actor.base_sigma_schedule=constant \
    rl.actor.base_sigma=0.015 \
    rl.actor.sigma_min=0.003 \
    rl.actor.sigma_max=0.06 \
    rl.noise_guidance.learning_rate=3.0e-4 \
    rl.noise_guidance.weight_decay=1.0e-2 \
    rl.noise_guidance.batch_size=16 \
    rl.noise_guidance.initial_warmup_steps=64 \
    rl.noise_guidance.gradient_steps=16 \
    rl.ppo.num_iterations=100 \
    rl.ppo.downweight_actor_update_on_low_success=false \
    rl.eval.config_name="${ALG_NAME}" \
    rl.eval.alg_name="${ALG_NAME}" \
    rl.eval.addition_info="${ADDITION}" \
    rl.eval.scene_selection=expert \
    "rl.eval.scene_seed_file='${RAFE_OUTPUT_ROOT}/eval_scene_seeds_fixedlight_1030.json'" \
    rl.eval.interval=20 \
    rl.eval.num_episodes=100 \
    logging.mode="${WANDB_MODE:-disabled}" \
    "${EXTRA_OVERRIDES[@]}"
