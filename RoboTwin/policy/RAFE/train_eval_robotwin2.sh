#!/bin/bash
# bash train_eval_robotwin2.sh ${task_name} ${alg_name} ${task_config} ${expert_data_num} ${addition_info} ${seed} ${gpu_id}
# Example:
# bash train_eval_robotwin2.sh lift_pot maniflow_pointcloud_policy_robotwin2 demo_randomized 50 1112 0 0
# bash train_eval_robotwin2.sh lift_pot maniflow_image_timm_policy_robotwin2 demo_randomized 50 1112 0 0
# bash train_eval_robotwin2.sh lift_pot maniflow_image_transformer_policy_robotwin2 demo_randomized 50 1112 0 0


set -eo pipefail

train=${TRAIN:-true}
eval=${EVAL:-true}
train_task_config=${3} # setting for training, demo_clean or demo_randomized, add here for clarity
eval_task_config=${train_task_config} # use the same config for evaluation unless you override it manually

policy_name=RAFE
task_name=${1}
alg_name=${2} # alg_name is the algorithm name, e.g., robot_maniflow
task_config=${3}
expert_data_num=${4}
addition_info=${5}
seed=${6}
gpu_id=${7}
ckpt_setting=${task_config}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RAFE_OUTPUT_ROOT="${RAFE_OUTPUT_ROOT:-/media/Elements1/ljj/ManiFlow/outputs}"
eval_seed=${EVAL_SEED:-0}
eval_ckpt_tag=${EVAL_CKPT_TAG:-latest}
# Leave defaults to deploy_policy.yml; forward only explicit environment overrides.
scene_eval_args=()
for eval_override_entry in EVAL_SCENE_SELECTION:eval_scene_selection \
               EVAL_SCENE_SEED_FILE:eval_scene_seed_file \
               EVAL_NUM_EPISODES:eval_num_episodes \
               EVAL_MAX_SEED_TRIES:eval_max_seed_tries \
               EVAL_SCENE_CACHE_MODE:eval_scene_cache_mode \
               EVAL_SCENE_VALIDATION_CONFIG:eval_scene_validation_config \
               EVAL_SCENE_MANIFEST:eval_scene_manifest \
               EVAL_BASELINE_CHECKPOINT:eval_baseline_checkpoint; do
    env_key=${eval_override_entry%%:*}
    cli_key=${eval_override_entry#*:}
    if [ -n "${!env_key}" ]; then
        scene_eval_args+=("--${cli_key}" "${!env_key}")
    fi
done

cd "${SCRIPT_DIR}"

if [ "$train" = true ]; then
    echo "Training is enabled."
    if [ ! -d "/media/Elements1/ljj/ManiFlow/data/dataset/${task_name}-${task_config}-${expert_data_num}.zarr" ]; then
        bash process_data.sh ${task_name} ${task_config} ${expert_data_num}
    fi
    bash scripts/train_policy.sh ${alg_name} ${task_name} ${task_config} ${expert_data_num} ${addition_info} ${seed} ${gpu_id}
else
    echo "Training is disabled."
fi



# if eval is false, skip evaluation
if [ "$eval" = false ]; then
    echo "Evaluation is disabled."
    exit 0
else
    echo "Evaluation is enabled."
    echo "Evaluating policy with task: ${task_name}, config: ${task_config}, expert data num: ${expert_data_num}, seed: ${seed}, gpu id: ${gpu_id}"
fi

# Evaluate the trained policy
export CUDA_VISIBLE_DEVICES=${gpu_id}
export HYDRA_FULL_ERROR=1
export VK_ICD_FILENAMES="${SCRIPT_DIR}/scripts/nvidia_icd.json"
echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"

cd ../.. # move to root

PYTHONWARNINGS=ignore::UserWarning \
python script/eval_policy.py --config policy/$policy_name/deploy_policy.yml \
    --overrides \
    --config_name ${alg_name} \
    --task_name ${task_name} \
    --task_config ${eval_task_config} \
    --ckpt_setting ${ckpt_setting} \
    --expert_data_num ${expert_data_num} \
    --training_seed ${seed} \
    --seed ${eval_seed} \
    --policy_name ${policy_name} \
    --addition_info ${addition_info} \
    --alg_name ${alg_name} \
    --ckpt_tag "${eval_ckpt_tag}" \
    "${scene_eval_args[@]}"
