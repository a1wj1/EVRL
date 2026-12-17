#!/bin/bash
set -euo pipefail

# Rebuild Atari Freeway source VLM/memory from frozen source-task policies.
# The resulting run directory is consumed by run_target_atari.sh.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
cd "${REPO_ROOT}"

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

export DOMAIN=atari_freeway
export ALGORITHM=raddeepmdp
export LOSS_TYPE=similarity
export SAVEDIR=${SAVEDIR:-./save/atari_source}
mkdir -p "${SAVEDIR}"
export PROJECT_NAME=Qwen-2B-G
export SOURCE_STEPS_PER_TASK=10000
export SOURCE_VLM_START_STEPS=0
export TARGET_STEPS=0
SOURCE_POLICY_ROOT=${SOURCE_POLICY_ROOT:-./save/atari/best_model}
SEEDS=(1)
TARGET_TASKS=(0)

for TARGET_TASK in "${TARGET_TASKS[@]}"; do
    case ${TARGET_TASK} in
        0) SOURCE_TAG=1234; SOURCE_TASKS=(1 2 3 4) ;;
        1) SOURCE_TAG=0234; SOURCE_TASKS=(0 2 3 4) ;;
        2) SOURCE_TAG=0134; SOURCE_TASKS=(0 1 3 4) ;;
        3) SOURCE_TAG=0124; SOURCE_TASKS=(0 1 2 4) ;;
        4) SOURCE_TAG=0123; SOURCE_TASKS=(0 1 2 3) ;;
    esac
    SOURCE_POLICY_DIRS=(
        "${SOURCE_POLICY_ROOT}"
        "${SOURCE_POLICY_ROOT}"
        "${SOURCE_POLICY_ROOT}"
        "${SOURCE_POLICY_ROOT}"
    )

    for SEED in "${SEEDS[@]}"; do
        echo "========== Rebuild Atari source: source=${SOURCE_TAG} target=${TARGET_TASK} seed=${SEED} =========="
        MUJOCO_GL="osmesa" \
        LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu/nvidia-opengl/:${LD_LIBRARY_PATH:-}" \
        python train_source_atari.py \
            --algorithm ${ALGORITHM} \
            --project_name ${PROJECT_NAME} \
            --domain_name ${DOMAIN} \
            --work_dir ${SAVEDIR}/${DOMAIN}_${ALGORITHM}_${LOSS_TYPE}_rebuild_source_${SOURCE_TAG}_target_${TARGET_TASK}_seed_${SEED} \
            --loss_type ${LOSS_TYPE} \
            --source_rebuild_only \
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
            --save_tb \
            --save_model
    done
done
