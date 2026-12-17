#!/bin/bash
set -euo pipefail

# Build Walker (DMC) source VLM(s) from frozen expert policies.
# The resulting run directories are consumed by run_target_dmc.sh.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
cd "${REPO_ROOT}"

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

SAVEDIR=${SAVEDIR:-./save/walker_source}
SEEDS=(1)
TASKS=(run)

SOURCE_STEPS=10000
SOURCE_DATA_LEN=1000
QUANTILE=95

POLICY_DIR_STAND=${POLICY_DIR_STAND:-./save/walker/best_model}
POLICY_DIR_WALK=${POLICY_DIR_WALK:-./save/walker/best_model}
POLICY_DIR_RUN=${POLICY_DIR_RUN:-./save/walker/best_model}

mkdir -p "${SAVEDIR}"

for TASK in "${TASKS[@]}"; do
    case "${TASK}" in
        stand) POLICY_DIR=${POLICY_DIR_STAND}; DUMMY_TARGET=walk ;;
        walk)  POLICY_DIR=${POLICY_DIR_WALK};  DUMMY_TARGET=run ;;
        run)   POLICY_DIR=${POLICY_DIR_RUN};   DUMMY_TARGET=stand ;;
    esac

    for SEED in "${SEEDS[@]}"; do
        WORK_PREFIX=${SAVEDIR}/source_vlm_${TASK}_seed_${SEED}
        echo "========== Build Walker source VLM: task=${TASK}, seed=${SEED} =========="

        MUJOCO_GL="${MUJOCO_GL:-osmesa}" \
        LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu/nvidia-opengl/:${LD_LIBRARY_PATH:-}" \
        python train_source_dmc.py \
            --algorithm raddeepmdp \
            --project_name "Qwen2-VL-Walker-source-${TASK}" \
            --domain_name walker \
            --work_dir "${WORK_PREFIX}" \
            --loss_type similarity \
            --source_tasks "${TASK}" \
            --source_weights 1.0 \
            --source_policy_dirs "${POLICY_DIR}" \
            --target_task "${DUMMY_TARGET}" \
            --source_steps_per_task "${SOURCE_STEPS}" \
            --source_vlm_start_steps 0 \
            --target_steps 0 \
            --data_len "${SOURCE_DATA_LEN}" \
            --quantile "${QUANTILE}" \
            --replay_buffer_capacity 100000 \
            --encoder_type pixel \
            --decoder_type identity \
            --action_repeat 4 \
            --hidden_dim 1024 \
            --encoder_feature_dim 64 \
            --num_filters 32 \
            --batch_size 512 \
            --frame_stack 3 \
            --init_steps 1000 \
            --load_critic_best 0 \
            --critic_lr 2e-4 \
            --actor_lr 2e-4 \
            --encoder_lr 2e-4 \
            --alpha_lr 1e-4 \
            --critic_tau 0.01 \
            --encoder_tau 0.05 \
            --alpha_beta 0.5 \
            --init_temperature 0.1 \
            --vlm_freq 10 \
            --z_score_value 5000 \
            --pre_transform_image_size 100 \
            --image_size 108 \
            --data_augs translate \
            --total_frames 1000 \
            --seed "${SEED}"

        RUN_DIR=$(ls -dt "${WORK_PREFIX}"_* | head -n 1)
        MODEL_DIR=${RUN_DIR}/buffer/model_source
        if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
            echo "ERROR: source VLM was not generated for ${TASK}: ${MODEL_DIR}" >&2
            exit 1
        fi
        MODEL_LINK=${SAVEDIR}/model_source_${TASK}
        if ln -sfn "${MODEL_DIR}" "${MODEL_LINK}" 2>/dev/null; then
            echo "========== Source VLM link: ${MODEL_LINK} -> ${MODEL_DIR} =========="
        else
            printf '%s\n' "${MODEL_DIR}" > "${MODEL_LINK}.path"
        fi
        echo "========== Walker source ready: task=${TASK}, run=${RUN_DIR} =========="
    done
done
