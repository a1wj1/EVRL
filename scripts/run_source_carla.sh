#!/bin/bash
set -euo pipefail

# Build CARLA source VLM(s) from frozen expert policies.
# Prerequisite: one CARLA server is already running on ${PORT}, e.g.
#   CUDA_VISIBLE_DEVICES=0 ./CarlaUE4.sh -opengl -RenderOffScreen \
#       -carla-rpc-port=${PORT} -graphicsadapter=0

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
cd "${REPO_ROOT}"

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

SAVEDIR=${SAVEDIR:-./save/carla_source}
PORT=${PORT:-20002}
TRAFFIC_MANAGER_PORT=${TRAFFIC_MANAGER_PORT:-20502}
SEEDS=(1)
TASKS=(highway)

SOURCE_STEPS=10000
SOURCE_DATA_LEN=1000
QUANTILE=95

POLICY_DIR_HIGHWAY=${POLICY_DIR_HIGHWAY:-./save/best_model/highway}
POLICY_DIR_GHOST_STATIC=${POLICY_DIR_GHOST_STATIC:-./save/best_model/ghost_static}
POLICY_DIR_SHELTER_CAR=${POLICY_DIR_SHELTER_CAR:-./save/best_model/shelter}

mkdir -p "${SAVEDIR}"

for TASK in "${TASKS[@]}"; do
    case "${TASK}" in
        highway)
            POLICY_DIR=${POLICY_DIR_HIGHWAY}
            DUMMY_TARGET=ghost_static
            ;;
        ghost_static)
            POLICY_DIR=${POLICY_DIR_GHOST_STATIC}
            DUMMY_TARGET=shelter_car
            ;;
        shelter_car)
            POLICY_DIR=${POLICY_DIR_SHELTER_CAR}
            DUMMY_TARGET=highway
            ;;
    esac

    for SEED in "${SEEDS[@]}"; do
        WORK_PREFIX=${SAVEDIR}/source_vlm_${TASK}_seed_${SEED}
        echo "========== Build CARLA source VLM: task=${TASK}, seed=${SEED} =========="

        python train_source_carla.py \
            --port "${PORT}" \
            --trafficManagerPort "${TRAFFIC_MANAGER_PORT}" \
            --algorithm deepmdp \
            --domain_name carla \
            --project_name "Qwen2.5-VL-3B-CARLA-source-${TASK}" \
            --work_dir "${WORK_PREFIX}" \
            --loss_type similarity \
            --source_tasks "${TASK}" \
            --source_policy_dirs "${POLICY_DIR}" \
            --target_task "${DUMMY_TARGET}" \
            --source_steps_per_task "${SOURCE_STEPS}" \
            --source_vlm_start_steps 0 \
            --source_ft_tail_steps "${SOURCE_STEPS}" \
            --target_steps 0 \
            --vlm_model qwen \
            --vlm_action_mode text \
            --source_data_len "${SOURCE_DATA_LEN}" \
            --data_len "${SOURCE_DATA_LEN}" \
            --quantile "${QUANTILE}" \
            --replay_buffer_capacity 100000 \
            --encoder_type pixelCarla \
            --decoder_type identity \
            --action_repeat 4 \
            --hidden_dim 1024 \
            --encoder_feature_dim 50 \
            --num_filters 32 \
            --batch_size 128 \
            --frame_stack 3 \
            --image_size 128 \
            --total_frames 10000 \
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
        echo "========== CARLA source ready: task=${TASK}, run=${RUN_DIR} =========="
    done
done
