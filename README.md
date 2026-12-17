# EVRL

Main-method code for the paper. The pipeline has two stages:

1. **Source construction**: collect data with frozen source-task expert policies and train a source VLM plus source memory.
2. **Target training**: load the source artifacts, train on the target task with VLM-based replay and guidance, and evaluate at the end of training.

---

## 1. Environment setup

The instructions below assume Linux (Ubuntu 20.04/22.04) with CUDA. The scripts use bash, `MUJOCO_GL=osmesa`, `LD_LIBRARY_PATH`, and CARLA's `CarlaUE4.sh`, so Linux is recommended.

### 1.1 Python environments

CARLA and Atari/DMC use **different Python versions**, so create two separate conda environments.

**CARLA: Python 3.8** (the CARLA 0.9.6 Python API in this setup is built for Python 3.8):

```bash
conda create -n evrl_carla python=3.8 -y
conda activate evrl_carla
```

**Atari and DMC: Python 3.9**:

```bash
conda create -n evrl_atari_dmc python=3.9 -y
conda activate evrl_atari_dmc
```

Install PyTorch in each environment (choose the command matching your CUDA version; the example below is for CUDA 12.1):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Install the shared dependencies in both environments. On Python 3.8, pip will resolve to the newest versions that still support it; if needed, pin e.g. `transformers==4.49.0` and `numpy<2` (Qwen2.5-VL requires `transformers>=4.49`).

```bash
pip install numpy scipy scikit-learn scikit-image matplotlib seaborn \
            pandas tqdm opencv-python imageio omegaconf \
            gym==0.25.2 dm_env skvideo kornia faiss-cpu \
            transformers peft accelerate datasets huggingface_hub \
            qwen_vl_utils swanlab
```

Install the Atari-only dependencies in `evrl_atari_dmc` (Python 3.9):

```bash
pip install gymnasium stable-baselines3 \
            "gymnasium[atari]" "gymnasium[accept-rom-license]"
```

For other specific Python environment dependencies, please refer to requirements_py38.txt and requirements_py39.txt.

If you are behind a firewall, set a HuggingFace mirror (the scripts already provide default values, which you can override):

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

### 1.2 CARLA 0.9.6

The code was developed against **CARLA 0.9.6** (`carla.Client`, `carla.WorldSettings`, `carla.command.DestroyActor`, etc.).

1. Download CARLA from https://github.com/carla-simulator/carla/releases, e.g.: (0.9.6) http://carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_0.9.6.tar.gz. Denote the directory as `CARLA_ROOT`.
2. Install the Python API in the **`evrl_carla` (Python 3.8)** environment, using the artifact that matches Python 3.8.

3. Start a CARLA server before running any CARLA script:

```bash
CUDA_VISIBLE_DEVICES=0 ./CarlaUE4.sh --world-port=20002
```

If your ports differ, override the script variables `PORT` and `TRAFFIC_MANAGER_PORT`.

### 1.3 Atari / DMC

- Atari Freeway: Following CKA-RL: [NeurIPS 2025\] Continual Knowledge Adaptation for Reinforcement Learning (github.com)](https://github.com/Fhujinwu/CKA-RL)
- DMC: Following Dm_control: [google-deepmind/dm_control: Google DeepMind's software stack for physics-based simulation and Reinforcement Learning environments, using MuJoCo. (github.com)](https://github.com/google-deepmind/dm_control)

### 1.4 Pretrained expert policies

Source construction requires frozen expert-policy checkpoints for the source tasks. Prepare them and set the corresponding variables:

| Domain | Script variables | Default path |
|---|---|---|
| CARLA | `POLICY_DIR_HIGHWAY` / `POLICY_DIR_GHOST_STATIC` / `POLICY_DIR_SHELTER_CAR` | `./save/best_model/{highway,ghost_static,shelter}` |
| Atari | `SOURCE_POLICY_ROOT` | `./save/atari/best_model` |
| DMC | `POLICY_DIR_STAND` / `POLICY_DIR_WALK` / `POLICY_DIR_RUN` | `./save/walker/best_model` |

---

The DeepMDP method can be used for training expert policies.



## 2. Training

Activate the matching environment before running a domain: `evrl_carla` (Python 3.8) for CARLA, `evrl_atari_dmc` (Python 3.9) for Atari and DMC. Run all scripts from the repository root (the scripts `cd` there automatically):

```bash
conda activate evrl_carla     # or: conda activate evrl_atari_dmc
cd /path/to/EVRL
bash scripts/run_source_<domain>.sh        # step 1: build source artifacts
SOURCE_RUN=<source run directory> bash scripts/run_target_<domain>.sh   # step 2: target training + evaluation
```

For example of carla, 

```bash
# start carla
CUDA_VISIBLE_DEVICES=0 ./CarlaUE4.sh --world-port=20002

# source: build the source VLM for highway / ghost_static / shelter_car
bash scripts/run_source_carla.sh

# target: train on highway (default) from the built source
SOURCE_RUN=./save/carla_source/source_vlm_highway_seed_1_* \
    bash scripts/run_target_carla.sh
```



## 3 Output layout

Each run appends the seed and a timestamp to `work_dir`. The directory contains:

- `args.json`: arguments used for this run
- `model/`: RL checkpoints (`actor_best.pt`, `critic_best.pt`, ...)
- `buffer/`:  `model_source/` (source VLM), `memory_source/` / `memory_target/`
- `res_dir/`: evaluation files and `terminal.log`

---



## 4. Evaluation

Evaluation is built into `train_target_*.py`; the target scripts evaluate automatically when training finishes.

## 5.Experimental results

We have stored the relevant experimental data in `experimental_results/data`. The content of each txt file consists of the results of a round evaluated with a single seed. `experimental_results/learning_er` contains some ER data from the training process.
