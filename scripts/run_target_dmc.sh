#!/bin/bash
set -euo pipefail

# Target training for DMC Walker, initialized from pre-built source artifacts.
# Set SOURCE_RUN to a run directory produced by run_source_dmc.sh, e.g.
#   ./save/walker_source/source_vlm_stand_seed_1_<timestamp>_<pid>

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
cd "${REPO_ROOT}"

export HF_ENDPOINT=${HF_ENDPOINT:-https://aifasthub.com}

DOMAIN=walker
ALGORITHM=raddeepmdp
LOSS_TYPE=similarity
SAVEDIR=${SAVEDIR:-./save}
PROJECT_NAME=${PROJECT_NAME:-Qwen-2B-G}
SOURCE_STEPS_PER_TASK=${SOURCE_STEPS_PER_TASK:-10000}
SOURCE_VLM_START_STEPS=${SOURCE_VLM_START_STEPS:-0}
TARGET_STEPS=${TARGET_STEPS:-100000}
TARGET_TASK=${TARGET_TASK:-walk}
SEED=${SEED:-1607}

SOURCE_RUN=${SOURCE_RUN:-}
if [[ -z "${SOURCE_RUN}" ]]; then
    echo "ERROR: set SOURCE_RUN to a source run produced by run_source_dmc.sh" >&2
    exit 1
fi
if [[ ! -d "${SOURCE_RUN}" ]]; then
    echo "ERROR: source run directory does not exist: ${SOURCE_RUN}" >&2
    exit 1
fi

case "${TARGET_TASK}" in
    stand) SOURCE_TASKS=(walk run) ;;
    walk)  SOURCE_TASKS=(stand run) ;;
    run)   SOURCE_TASKS=(stand walk) ;;
    *) echo "ERROR: unknown Walker target task: ${TARGET_TASK}" >&2; exit 1 ;;
esac

mkdir -p "${SAVEDIR}"

echo "========== Walker target=${TARGET_TASK}, seed=${SEED}, source=${SOURCE_RUN} =========="

MUJOCO_GL="osmesa" \
LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu/nvidia-opengl/:${LD_LIBRARY_PATH:-}" \
python train_target_dmc.py \
    --algorithm ${ALGORITHM} \
    --project_name ${PROJECT_NAME} \
    --domain_name ${DOMAIN} \
    --work_dir ${SAVEDIR}/${DOMAIN}_${ALGORITHM}_${LOSS_TYPE}_tgt_${TARGET_TASK} \
    --loss_type ${LOSS_TYPE} \
    --encoder_type pixel \
    --decoder_type identity \
    --replay_buffer_capacity 100000 \
    --source_tasks "${SOURCE_TASKS[@]}" \
    --target_task ${TARGET_TASK} \
    --source_weights 0.5 0.5 \
    --source_steps_per_task ${SOURCE_STEPS_PER_TASK} \
    --source_vlm_start_steps ${SOURCE_VLM_START_STEPS} \
    --target_steps ${TARGET_STEPS} \
    --init_steps 1000 \
    --action_repeat 4 \
    --total_frames 1000 \
    --frame_stack 3 \
    --seed ${SEED} \
    --critic_lr 2e-4 \
    --actor_lr 2e-4 \
    --encoder_lr 2e-4 \
    --alpha_lr 1e-4 \
    --encoder_feature_dim 64 \
    --critic_tau 0.01 \
    --encoder_tau 0.05 \
    --alpha_beta 0.5 \
    --init_temperature 0.1 \
    --eval_freq 20 \
    --num_eval_episodes 10 \
    --batch_size 512 \
    --hidden_dim 1024 \
    --num_filters 32 \
    --vlm_freq 10 \
    --load_critic_best 0 \
    --z_score_value 5000 \
    --pre_transform_image_size 100 \
    --image_size 108 \
    --data_augs translate \
    --target_init_from_source \
    --target_init_checkpoint best \
    --resume \
    --resume_model_path "${SOURCE_RUN}/model" \
    --resume_vlm_path "${SOURCE_RUN}/buffer" \
    --resume_memory_path "${SOURCE_RUN}/buffer/memory_source" \
    --critic_replay_mode mixed \
    --save_tb \
    --save_model \
    --save_video
