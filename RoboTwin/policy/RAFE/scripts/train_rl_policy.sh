#!/bin/bash
set -eo pipefail

# bash scripts/train_rl_policy.sh ${alg_name} ${task_name} ${setting} ${expert_data_num} ${addition_info} ${seed} ${gpu_id} ${pretrained_ckpt} [task_config] [Hydra overrides...]
#
# Runtime switches:
#   TRAIN=false EVAL=true bash scripts/train_rl_policy.sh ...

train=${TRAIN:-true}
eval=${EVAL:-false}

alg_name=${1:-reinflow_rl_pointcloud_robotwin2_expert_interp}
task_name=${2}
setting=${3}
expert_data_num=${4}
addition_info=${5}
seed=${6}
gpu_id=${7}
pretrained_ckpt=${8}
task_config=${9:-demo_clean_ur5}
extra_overrides=("${@:10}")

is_blank() {
    [ -z "${1//[[:space:]]/}" ]
}

if is_blank "${alg_name}" || is_blank "${task_name}" || is_blank "${setting}" || \
   is_blank "${expert_data_num}" || is_blank "${addition_info}" || \
   is_blank "${seed}" || is_blank "${gpu_id}"; then
    echo -e "\033[31mMissing or blank required arguments.\033[0m"
    echo "Usage: bash scripts/train_rl_policy.sh reinflow_rl_pointcloud_robotwin2 <task> <setting> <expert_data_num> <addition> <seed> <gpu_id> <pretrained_ckpt> [task_config]"
    exit 1
fi

if ! [[ "${expert_data_num}" =~ ^[0-9]+$ ]]; then
    echo -e "\033[31mInvalid expert_data_num: ${expert_data_num}. Positional arguments may be shifted.\033[0m"
    exit 1
fi

if ! [[ "${seed}" =~ ^[0-9]+$ ]]; then
    echo -e "\033[31mInvalid seed: ${seed}. Positional arguments may be shifted.\033[0m"
    exit 1
fi

if ! [[ "${gpu_id}" =~ ^[0-9]+$ ]]; then
    echo -e "\033[31mInvalid gpu_id: ${gpu_id}. Positional arguments may be shifted.\033[0m"
    exit 1
fi

config_name=${alg_name}
exp_name=${task_name}-${alg_name}-${addition_info}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAFE_POLICY_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export RAFE_OUTPUT_ROOT="${RAFE_OUTPUT_ROOT:-/media/Elements1/ljj/ManiFlow/outputs}"
run_dir="${RAFE_RUN_DIR:-${RAFE_OUTPUT_ROOT}/${exp_name}_seed${seed}}"
export RAFE_RUN_DIR="${run_dir}"
policy_name=RAFE
eval_policy_name=${RL_EVAL_POLICY_NAME:-RAFE}
eval_task_config=${EVAL_TASK_CONFIG:-${task_config}}
eval_ckpt_setting=${EVAL_CKPT_SETTING:-${task_config}}
eval_seed=${EVAL_SEED:-0}
eval_ckpt_tag=${EVAL_CKPT_TAG:-best}
# YAML owns evaluation settings unless the caller explicitly overrides them.
# Periodic evaluation reads rl.eval; standalone evaluation reads deploy_policy.yml.
scene_eval_args=()
scene_eval_overrides=()
add_scene_eval_override() {
    local env_key=$1 config_key=$2 cli_key=$3
    local value=${!env_key}
    if [ -n "${value}" ]; then
        scene_eval_args+=("--${cli_key}" "${value}")
        if [ "${config_key}" = baseline_checkpoint ]; then
            scene_eval_overrides+=("rl.eval.${config_key}=\"${value}\"")
        else
            scene_eval_overrides+=("rl.eval.${config_key}=${value}")
        fi
    fi
}
add_scene_eval_override EVAL_SCENE_SELECTION scene_selection eval_scene_selection
add_scene_eval_override EVAL_SCENE_SEED_FILE scene_seed_file eval_scene_seed_file
add_scene_eval_override EVAL_NUM_EPISODES num_episodes eval_num_episodes
add_scene_eval_override EVAL_MAX_SEED_TRIES max_seed_tries eval_max_seed_tries
add_scene_eval_override EVAL_SCENE_CACHE_MODE scene_cache_mode eval_scene_cache_mode
add_scene_eval_override EVAL_SCENE_VALIDATION_CONFIG scene_validation_config eval_scene_validation_config
add_scene_eval_override EVAL_SCENE_MANIFEST scene_manifest eval_scene_manifest
add_scene_eval_override EVAL_BASELINE_CHECKPOINT baseline_checkpoint eval_baseline_checkpoint
for eval_override_entry in RL_EVAL_POLICY_NAME:policy_name EVAL_TASK_CONFIG:task_config \
               EVAL_CKPT_SETTING:ckpt_setting EVAL_SEED:seed; do
    env_key=${eval_override_entry%%:*}
    config_key=${eval_override_entry#*:}
    if [ -n "${!env_key}" ]; then
        scene_eval_overrides+=("rl.eval.${config_key}=${!env_key}")
    fi
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFLOW_POLICY_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROBOTWIN_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
WORKSPACE_DIR="${MANIFLOW_POLICY_DIR}/ManiFlow/maniflow/workspace"
export VK_ICD_FILENAMES="${SCRIPT_DIR}/nvidia_icd.json"
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=${gpu_id}
export CUROBO_TORCH_COMPILE=${CUROBO_TORCH_COMPILE:-0}
export CUROBO_TORCH_COMPILE_DISABLE=${CUROBO_TORCH_COMPILE_DISABLE:-1}
PYTHON_BIN=${PYTHON_BIN:-python}
if ! command -v ${PYTHON_BIN} >/dev/null 2>&1; then
    PYTHON_BIN=python3
fi

runtime_overrides=()
if [ -n "${DEBUG:-}" ]; then
    runtime_overrides+=("training.debug=${DEBUG}")
fi
if [[ "${DEBUG:-}" = True || "${DEBUG:-}" = true ]]; then
    runtime_overrides+=("logging.mode=offline")
    echo -e "\033[33m=== RL DEBUG MODE ===\033[0m"
else
    echo -e "\033[33m=== RL TRAINING MODE ===\033[0m"
fi

echo -e "\033[36m=== Parsed RL script args ===\033[0m"
echo "alg_name=${alg_name}"
echo "task_name=${task_name}"
echo "setting=${setting}"
echo "expert_data_num=${expert_data_num}"
echo "addition_info=${addition_info}"
echo "seed=${seed}"
echo "gpu_id=${gpu_id}"
echo "task_config=${task_config}"
echo "run_dir=${run_dir}"

if [ "${train}" = true ] && [ -z "${pretrained_ckpt}" ]; then
    echo -e "\033[31mMissing pretrained checkpoint path.\033[0m"
    echo "Usage: bash scripts/train_rl_policy.sh reinflow_rl_pointcloud_robotwin2 <task> <setting> <expert_data_num> <addition> <seed> <gpu_id> <pretrained_ckpt> [task_config]"
    exit 1
fi

if [ "${train}" = true ]; then
    cd "${WORKSPACE_DIR}"

    echo -e "\033[32m=== Starting RAFE PPO Fine-tuning ===\033[0m"
    ${PYTHON_BIN} train_reinflow_rl_robotwin2_workspace.py \
        --config-name=${config_name}.yaml \
        task_name=${task_name} \
        task_config=${task_config} \
        "hydra.run.dir='${run_dir}'" \
        training.seed=${seed} \
        training.device="cuda:0" \
        exp_name=${exp_name} \
        expert_data_num=${expert_data_num} \
        setting=${setting} \
        "rl.pretrained_checkpoint_path='${pretrained_ckpt}'" \
        rl.eval.config_name=${config_name} \
        rl.eval.alg_name=${alg_name} \
        rl.eval.addition_info=${addition_info} \
        "${runtime_overrides[@]}" \
        "${scene_eval_overrides[@]}" \
        "${extra_overrides[@]}"
else
    echo -e "\033[33m=== RL training disabled ===\033[0m"
fi

if [ "${eval}" = false ]; then
    echo -e "\033[33m=== Evaluation disabled ===\033[0m"
    exit 0
fi

echo -e "\033[32m=== Evaluating RAFE exported Flow Actor ===\033[0m"
echo -e "\033[33mckpt tag: ${eval_ckpt_tag}, eval policy: ${eval_policy_name}, gpu id: ${gpu_id}\033[0m"

cd "${ROBOTWIN_ROOT}"

PYTHONWARNINGS=ignore::UserWarning \
${PYTHON_BIN} script/eval_policy.py --config policy/${policy_name}/deploy_policy.yml \
    --overrides \
    --config_name ${config_name} \
    --task_name ${task_name} \
    --task_config ${eval_task_config} \
    --ckpt_setting ${eval_ckpt_setting} \
    --expert_data_num ${expert_data_num} \
    --training_seed ${seed} \
    --seed ${eval_seed} \
    --policy_name ${eval_policy_name} \
    --addition_info ${addition_info} \
    --alg_name ${alg_name} \
    --ckpt_tag ${eval_ckpt_tag} \
    "${scene_eval_args[@]}"
