#!/bin/bash
set -euo pipefail

# Target training for CARLA, initialized from pre-built source artifacts.
# Prerequisite: one CARLA server is already running on ${PORT}.
#   CUDA_VISIBLE_DEVICES=0 ./CarlaUE4.sh -opengl -RenderOffScreen \
#       -carla-rpc-port=${PORT} -graphicsadapter=0
# Set SOURCE_RUN to the run directory produced by run_source_carla.sh
# (or to a multi-source run built with --source_build_only).

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
cd "${REPO_ROOT}"

export HF_ENDPOINT=${HF_ENDPOINT:-https://aifasthub.com}

DOMAIN=carla
ALGORITHM=deepmdp
LOSS_TYPE=similarity
VLM_MODEL=qwen
PROJECT_NAME=${PROJECT_NAME:-Qwen2.5-VL-3B-CARLA}
SAVEDIR=${SAVEDIR:-./save}
PORT=${PORT:-20000}
TRAFFIC_MANAGER_PORT=${TRAFFIC_MANAGER_PORT:-20500}
TARGET_TASK=${TARGET_TASK:-highway}
SEED=${SEED:-3}
TARGET_STEPS=${TARGET_STEPS:-100000}
RETRIEVAL_THRESHOLD=${RETRIEVAL_THRESHOLD:-0.93}
MEMORY_MERGE_THRESHOLD=${MEMORY_MERGE_THRESHOLD:-0.96}
VLM_LOSS_WEIGHT=${VLM_LOSS_WEIGHT:-5}

SOURCE_RUN=${SOURCE_RUN:-}
if [[ -z "${SOURCE_RUN}" ]]; then
    echo "ERROR: set SOURCE_RUN to the source run directory produced by run_source_carla.sh" >&2
    exit 1
fi
if [[ ! -d "${SOURCE_RUN}" ]]; then
    echo "ERROR: source run directory does not exist: ${SOURCE_RUN}" >&2
    exit 1
fi

case "${TARGET_TASK}" in
    highway)      SOURCE_TASKS=(shelter_car ghost_static) ;;
    ghost_static) SOURCE_TASKS=(highway shelter_car) ;;
    shelter_car)  SOURCE_TASKS=(highway ghost_static) ;;
    *) echo "ERROR: unknown CARLA target task: ${TARGET_TASK}" >&2; exit 1 ;;
esac

WORK_DIR=${SAVEDIR}/${DOMAIN}_${ALGORITHM}_${LOSS_TYPE}_${VLM_MODEL}_tgt_${TARGET_TASK}
mkdir -p "${SAVEDIR}"

echo "========== CARLA target=${TARGET_TASK}, seed=${SEED}, source=${SOURCE_RUN} =========="

python train_target_carla.py \
    --port "${PORT}" \
    --trafficManagerPort "${TRAFFIC_MANAGER_PORT}" \
    --algorithm "${ALGORITHM}" \
    --project_name "${PROJECT_NAME}" \
    --domain_name "${DOMAIN}" \
    --work_dir "${WORK_DIR}" \
    --loss_type "${LOSS_TYPE}" \
    --vlm_loss_weight "${VLM_LOSS_WEIGHT}" \
    --vlm_model "${VLM_MODEL}" \
    --vlm_action_mode text \
    --critic_replay_mode mixed \
    --source_tasks "${SOURCE_TASKS[@]}" \
    --target_task "${TARGET_TASK}" \
    --source_steps_per_task 0 \
    --source_vlm_start_steps 0 \
    --source_ft_tail_steps 0 \
    --target_steps "${TARGET_STEPS}" \
    --resume \
    --resume_model_path "${SOURCE_RUN}" \
    --resume_vlm_path "${SOURCE_RUN}" \
    --resume_memory_path "${SOURCE_RUN}" \
    --target_init_from_source \
    --target_init_checkpoint best \
    --retrieval_similarity_threshold "${RETRIEVAL_THRESHOLD}" \
    --memory_merge_similarity_threshold "${MEMORY_MERGE_THRESHOLD}" \
    --replay_buffer_capacity 100000 \
    --num_train_steps "${TARGET_STEPS}" \
    --init_steps 1000 \
    --encoder_type pixelCarla \
    --decoder_type identity \
    --img_source video \
    --resource_files 'distractors/*.mp4' \
    --action_repeat 4 \
    --critic_tau 0.01 \
    --encoder_tau 0.05 \
    --decoder_weight_lambda 0.0000001 \
    --hidden_dim 1024 \
    --total_frames 10000 \
    --num_filters 32 \
    --batch_size 128 \
    --init_temperature 0.1 \
    --alpha_lr 1e-4 \
    --alpha_beta 0.5 \
    --seed "${SEED}" \
    --frame_stack 3 \
    --image_size 128 \
    --eval_freq 100 \
    --num_eval_episodes 10 \
    --vlm_freq 10 \
    --load_critic_best 0 \
    --z_score_value 5000 \
    --quantile 95 \
    --save_tb \
    --save_model \
    --save_video
