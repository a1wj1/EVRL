#!/bin/bash
set -euo pipefail

# Target training for Atari Freeway, initialized from a rebuilt source run.
# Set SOURCE_RUN to the run directory produced by run_source_atari.sh.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
cd "${REPO_ROOT}"

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

DOMAIN=atari_freeway
ALGORITHM=raddeepmdp
LOSS_TYPE=similarity
SAVEDIR=${SAVEDIR:-./save}
PROJECT_NAME=${PROJECT_NAME:-Qwen-2B-G}
SOURCE_STEPS_PER_TASK=${SOURCE_STEPS_PER_TASK:-20000}
SOURCE_VLM_START_STEPS=${SOURCE_VLM_START_STEPS:-0}
TARGET_STEPS=${TARGET_STEPS:-100000}
SOURCE_POLICY_DIR=${SOURCE_POLICY_DIR:-./save/atari/best_model}
TARGET_TASK=${TARGET_TASK:-0}
SEEDS=(${SEEDS:-1 2 3 4 5})

SOURCE_RUN=${SOURCE_RUN:-}
if [[ -z "${SOURCE_RUN}" ]]; then
    echo "ERROR: set SOURCE_RUN to the rebuilt source run produced by run_source_atari.sh" >&2
    exit 1
fi
if [[ ! -d "${SOURCE_RUN}" ]]; then
    echo "ERROR: source run directory does not exist: ${SOURCE_RUN}" >&2
    exit 1
fi

case ${TARGET_TASK} in
    0) SOURCE_TAG=1234; SOURCE_TASKS=(1 2 3 4) ;;
    1) SOURCE_TAG=0234; SOURCE_TASKS=(0 2 3 4) ;;
    2) SOURCE_TAG=0134; SOURCE_TASKS=(0 1 3 4) ;;
    3) SOURCE_TAG=0124; SOURCE_TASKS=(0 1 2 4) ;;
    4) SOURCE_TAG=0123; SOURCE_TASKS=(0 1 2 3) ;;
    *) echo "ERROR: unknown Atari target task: ${TARGET_TASK}" >&2; exit 1 ;;
esac
SOURCE_POLICY_DIRS=(
    "${SOURCE_POLICY_DIR}"
    "${SOURCE_POLICY_DIR}"
    "${SOURCE_POLICY_DIR}"
    "${SOURCE_POLICY_DIR}"
)

mkdir -p "${SAVEDIR}"

for SEED in "${SEEDS[@]}"; do
    echo "========== Atari target=${TARGET_TASK} seed=${SEED}, source=${SOURCE_RUN} =========="
    MUJOCO_GL="osmesa" \
    LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu/nvidia-opengl/:${LD_LIBRARY_PATH:-}" \
    python train_target_atari.py \
        --algorithm ${ALGORITHM} \
        --project_name ${PROJECT_NAME} \
        --domain_name ${DOMAIN} \
        --work_dir ${SAVEDIR}/${DOMAIN}_${ALGORITHM}_${LOSS_TYPE}_tgt_${TARGET_TASK}_seed_${SEED} \
        --loss_type ${LOSS_TYPE} \
        --critic_replay_mode mixed \
        --encoder_type pixel \
        --decoder_type identity \
        --data_augs translate \
        --replay_buffer_capacity 100000 \
        --action_repeat 4 \
        --pre_transform_image_size 100 \
        --image_size 84 \
        --total_frames 1000 \
        --frame_stack 4 \
        --seed ${SEED} \
        --critic_lr 2e-4 \
        --actor_lr 2e-4 \
        --encoder_lr 2e-4 \
        --critic_tau 0.01 \
        --encoder_tau 0.05 \
        --init_temperature 0.1 \
        --alpha_lr 1e-4 \
        --alpha_beta 0.5 \
        --eval_freq 20 \
        --num_eval_episodes 10 \
        --batch_size 128 \
        --hidden_dim 1024 \
        --source_tasks "${SOURCE_TASKS[@]}" \
        --target_task ${TARGET_TASK} \
        --source_weights 0.25 0.25 0.25 0.25 \
        --source_steps_per_task ${SOURCE_STEPS_PER_TASK} \
        --source_vlm_start_steps ${SOURCE_VLM_START_STEPS} \
        --source_policy_dirs "${SOURCE_POLICY_DIRS[@]}" \
        --target_steps ${TARGET_STEPS} \
        --source_schedule random \
        --init_steps 1000 \
        --num_filters 32 \
        --encoder_feature_dim 128 \
        --vlm_freq 10 \
        --load_critic_best 0 \
        --z_score_value 5000 \
        --target_init_from_source \
        --target_init_checkpoint best \
        --resume \
        --resume_model_path "${SOURCE_RUN}/model" \
        --resume_vlm_path "${SOURCE_RUN}/buffer" \
        --resume_memory_path "${SOURCE_RUN}/buffer/memory_source" \
        --save_tb \
        --save_model
done
