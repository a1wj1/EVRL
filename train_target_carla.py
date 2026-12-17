import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

import utils_mt as utils
from agent.my_agent_carla import MYAgent
from agent.vlm_agent_carla_SFT import VLM_Agent
from carla_env.carla_env import CarlaEnv
from env_ids import carla_env_name2id
from logger import Logger
from source_trajectory_cache import (
    load_source_trajectory_cache,
    save_source_trajectory_cache,
    source_cache_metadata,
)
from video import VideoRecorder

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class NullLogger:
    def log(self, *args, **kwargs):
        return None

    def dump(self, *args, **kwargs):
        return None

    def log_histogram(self, *args, **kwargs):
        return None

    def log_param(self, *args, **kwargs):
        return None

    def log_image(self, *args, **kwargs):
        return None

    def log_video(self, *args, **kwargs):
        return None


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, 'isatty', lambda: False)() for stream in self.streams)


def finish_carla_env(env):
    """Release CARLA actors without using Gym's missing CarlaEnv.close()."""
    base_env = getattr(env, "unwrapped", env)
    finish = getattr(base_env, "finish", None)
    if callable(finish):
        try:
            finish()
        except Exception as exc:
            print(f"Warning: CARLA cleanup failed after results were saved: {exc}")
        return

    close = getattr(base_env, "close", None)
    if callable(close):
        try:
            close()
        except Exception as exc:
            print(f"Warning: environment cleanup failed after results were saved: {exc}")


def canonicalize_vlm_action(action, fallback=None):
    if fallback is None:
        fallback = np.array([0.0, 1.0], dtype=np.float32)
    else:
        fallback = np.asarray(fallback, dtype=np.float32).reshape(-1)
        if fallback.shape[0] != 2:
            fallback = np.array([0.0, 1.0], dtype=np.float32)

    if action is None:
        return fallback.copy()

    if isinstance(action, str):
        return fallback.copy()

    try:
        arr = np.asarray(action, dtype=np.float32).reshape(-1)
    except Exception:
        return fallback.copy()

    if arr.shape[0] != 2 or not np.all(np.isfinite(arr)):
        return fallback.copy()

    arr[0] = np.clip(arr[0], -1.0, 1.0)
    arr[1] = np.clip(arr[1], -1.0, 1.0)
    return arr.astype(np.float32, copy=False)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--algorithm', default='deepmdp', type=str)
    parser.add_argument('--domain_name', default='carla', choices=['carla'])
    parser.add_argument('--task_name', default='run')
    parser.add_argument('--scenarios', default='highway', choices=['highway', 'ghost_static', 'shelter_car'])
    parser.add_argument('--source_tasks', default=['highway', 'ghost_static'], nargs='+')
    parser.add_argument('--target_task', default='shelter_car', type=str)
    parser.add_argument('--source_weather_preset', default=None, type=str,
                        help='Optional source weather for CARLA weather-transfer runs.')
    parser.add_argument('--target_weather_preset', default=None, type=str,
                        help='Optional target weather for CARLA weather-transfer runs.')
    parser.add_argument('--image_size', default=128, type=int)
    parser.add_argument('--action_repeat', default=1, type=int)
    parser.add_argument('--frame_stack', default=3, type=int)
    parser.add_argument('--resource_files', type=str)
    parser.add_argument('--eval_resource_files', type=str)
    parser.add_argument('--img_source', default=None, type=str, choices=['color', 'noise', 'images', 'video', 'none'])
    parser.add_argument('--total_frames', default=1000, type=int)
    parser.add_argument('--loss_type', default='value', type=str, choices=['value', 'loss', 'similarity', 'anneal', 'expert'])
    parser.add_argument('--critic_replay_mode', default='target_only',
                        choices=['mixed', 'target_only', 'target_replace', 'source_only', 'source_warmup'],
                        help='Critic replay mode, including source-only replay throughout training or only during warm-up.')
    parser.add_argument('--fixed_rehearsal_ratio', default=None, type=float,
                        help='Use a fixed rehearsal-buffer ratio instead of the default decay.')
    parser.add_argument('--matched_replay_controls', action='store_true',
                        help='Use the matched-control 1-to-0 decay and sample saved rehearsal entries with replacement.')
    parser.add_argument('--source_critic_warmup_steps', default=0, type=int,
                        help='With source_warmup mode, use source-only critic batches before this target step.')
    parser.add_argument('--replay_buffer_capacity', default=100000, type=int)
    parser.add_argument('--init_steps', default=1000, type=int)
    parser.add_argument('--num_train_steps', default=200000, type=int)
    parser.add_argument('--source_steps', default=200000, type=int)
    parser.add_argument('--source_steps_per_task', default=20000, type=int)
    parser.add_argument('--source_vlm_start_steps', default=0, type=int)
    parser.add_argument('--source_ft_tail_steps', default=20000, type=int)
    parser.add_argument('--source_trajectory_cache_dir', default='', type=str,
                        help='Reuse saved source policy rollouts for source VLM fine-tuning.')
    parser.add_argument('--refresh_source_trajectory_cache', action='store_true',
                        help='Collect source rollouts again and replace the saved cache.')
    parser.add_argument('--target_steps', default=100000, type=int)
    parser.add_argument('--target_clear_source_memory_step', default=-1, type=int,
                        help='Clear restored source task memories after this many target steps; set <0 to disable.')
    parser.add_argument('--memory_ablation', default='both', type=str,
                        choices=['both', 'source_only', 'target_only', 'none'],
                        help='Memory source used during target training.')
    parser.add_argument('--source_replay_selection', default='relevance', type=str,
                        choices=['none', 'uniform', 'uniform_matched', 'uniform_no_retrieval', 'relevance'],
                        help='How source transitions enter target replay. uniform_matched keeps '
                             'EVRL memory/guidance but samples the restored source replay pool uniformly; '
                             'uniform_no_retrieval also disables target-time feature retrieval.')
    parser.add_argument('--target_memory_replay_only', action='store_true',
                        help='For matched replay controls, admit only retrieved target-memory '
                             'entries to rehearsal replay while retaining full-memory VLM guidance.')
    parser.add_argument('--guidance_mode', default='auto', type=str,
                        choices=['auto', 'covr', 'dual'],
                        help='Actor guidance: fixed COVR loss, EVRL dual gate, or infer from loss_type.')
    parser.add_argument('--batch_size', default=512, type=int)
    parser.add_argument('--hidden_dim', default=256, type=int)
    parser.add_argument('--k', default=3, type=int)
    parser.add_argument('--bisim_coef', default=0.5, type=float)
    parser.add_argument('--load_encoder', default=None, type=str)
    parser.add_argument('--vlm_freq', default=10, type=int)
    parser.add_argument('--load_critic_best', default=0, type=int)
    parser.add_argument('--critic_best_path', default=None, type=str)
    parser.add_argument('--eval_freq', default=10, type=int)
    parser.add_argument('--num_eval_episodes', default=10, type=int)
    parser.add_argument('--periodic_eval_steps', default=[10000, 25000, 50000, 75000, 100000],
                        nargs='*', type=int,
                        help='Target-task steps at which to save checkpoints for post-training evaluation.')
    parser.add_argument('--evaluate_periodic_checkpoints', default=False, action='store_true',
                        help='Evaluate each saved target-step checkpoint after target training.')
    parser.add_argument('--evaluate_vlm_ft_checkpoints', dest='evaluate_vlm_ft_checkpoints',
                        default=False, action='store_true',
                        help='Optionally evaluate numeric RL checkpoints saved after target VLM fine-tuning.')
    parser.add_argument('--disable_vlm_ft_checkpoint_evaluation', dest='evaluate_vlm_ft_checkpoints',
                        action='store_false',
                        help='Disable evaluation of numeric target VLM-fine-tuning checkpoints.')
    parser.add_argument('--vlm_ft_eval_steps', default=[5000, 15000, 30000, 50000, 75000],
                        nargs='*', type=int,
                        help='Numeric VLM-fine-tuning checkpoints evaluated when '
                             '--evaluate_vlm_ft_checkpoints is enabled.')
    parser.add_argument('--critic_lr', default=1e-3, type=float)
    parser.add_argument('--critic_beta', default=0.9, type=float)
    parser.add_argument('--critic_tau', default=0.005, type=float)
    parser.add_argument('--critic_target_update_freq', default=2, type=int)
    parser.add_argument('--actor_lr', default=1e-3, type=float)
    parser.add_argument('--actor_beta', default=0.9, type=float)
    parser.add_argument('--actor_log_std_min', default=-10, type=float)
    parser.add_argument('--actor_log_std_max', default=2, type=float)
    parser.add_argument('--actor_update_freq', default=2, type=int)
    parser.add_argument('--encoder_type', default='pixel', type=str, choices=['pixel', 'pixelCarla', 'identity'])
    parser.add_argument('--encoder_feature_dim', default=50, type=int)
    parser.add_argument('--encoder_lr', default=1e-3, type=float)
    parser.add_argument('--encoder_tau', default=0.005, type=float)
    parser.add_argument('--encoder_stride', default=1, type=int)
    parser.add_argument('--decoder_type', default='pixel', type=str, choices=['pixel', 'identity'])
    parser.add_argument('--decoder_lr', default=1e-3, type=float)
    parser.add_argument('--decoder_update_freq', default=1, type=int)
    parser.add_argument('--decoder_weight_lambda', default=0.0, type=float)
    parser.add_argument('--vlm_loss_weight', default=5.0, type=float,
                        help='Scale applied to similarity- and credibility-weighted VLM action loss.')
    parser.add_argument('--num_layers', default=4, type=int)
    parser.add_argument('--num_filters', default=32, type=int)
    parser.add_argument('--discount', default=0.99, type=float)
    parser.add_argument('--init_temperature', default=0.01, type=float)
    parser.add_argument('--alpha_lr', default=1e-3, type=float)
    parser.add_argument('--alpha_beta', default=0.9, type=float)
    parser.add_argument('--latent_dim', default=128, type=int)
    parser.add_argument('--seed', default=1, type=int)
    parser.add_argument('--work_dir', default='./log', type=str)
    parser.add_argument('--save_tb', default=False, action='store_true')
    parser.add_argument('--save_model', default=False, action='store_true')
    parser.add_argument('--save_buffer', default=False, action='store_true')
    parser.add_argument('--save_video', default=False, action='store_true')
    parser.add_argument('--render', default=False, action='store_true')
    parser.add_argument('--detach_encoder', default=False, action='store_true')
    parser.add_argument('--transition_model_type', default='', type=str,
                        choices=['', 'deterministic', 'probabilistic', 'ensemble'])
    parser.add_argument('--port', default=2000, type=int)
    parser.add_argument('--trafficManagerPort', default=8000, type=int)
    parser.add_argument('--worker_port_stride', default=2, type=int)
    parser.add_argument('--target_steps_per_switch', default=100000, type=int)
    parser.add_argument('--source_schedule', default='parallel', type=str,
                        choices=['parallel'])
    parser.add_argument('--multi_task', default=False, action='store_true')
    parser.add_argument('--use_mtsac', default=False, action='store_true')
    parser.add_argument('--use_mhsac', default=False, action='store_true')
    parser.add_argument('--data_len', default=500, type=int)
    parser.add_argument('--source_data_len', default=500, type=int,
                        help='Legacy compatibility option; source selection size is derived from --quantile.')
    parser.add_argument('--target_data_len', default=5000, type=int,
                        help='VLM finetune samples per target task. Default: use --data_len.')
    parser.add_argument('--quantile', default=95, type=int)
    parser.add_argument('--target_ft_filter', default='top5', choices=['top5', 'eddf'],
                        help='Target VLM sample filter; source top percentage is controlled by --quantile.')
    parser.add_argument('--z_score_value', default=5000, type=float)
    parser.add_argument('--project_name', default="None", type=str)
    parser.add_argument('--target_init_from_source', default=False, action='store_true')
    parser.add_argument('--disable_source_policy_init', default=False, action='store_true',
                        help='Do not initialize the target policy from resumed source policies.')
    parser.add_argument('--disable_source_vlm_init', default=False, action='store_true',
                        help='Start target training from the base VLM instead of the resumed source VLM.')
    parser.add_argument('--target_init_checkpoint', default='best', type=str,
                        choices=['best', 'latest'])
    parser.add_argument('--resume', default=False, action='store_true')
    parser.add_argument('--resume_vlm_path', default='', type=str)
    parser.add_argument('--resume_memory_path', default='', type=str)
    parser.add_argument('--resume_model_path', default='', type=str)
    parser.add_argument('--source_policy_dirs', default=[], nargs='*', type=str,
                        help='Per-source-task pretrained policy directories, aligned with --source_tasks order.')
    parser.add_argument('--source_vlm_only', default=False, action='store_true',
                        help='Build one source-task VLM and exit before target training.')
    parser.add_argument('--source_build_only', default=False, action='store_true',
                        help='Build source VLM and memory from multiple CARLA source tasks, then exit before target training.')
    parser.add_argument('--vlm_model', default='qwen', type=str, choices=['qwen', 'llava'],
                        help='VLM backbone family. Use llava for the non-Qwen ablation.')
    parser.add_argument('--qwen_backbone', default='3b', choices=['2b', '3b'],
                        help='Qwen checkpoint used by the current full-method trainer.')
    parser.add_argument('--visual_pool_mode', default='avg_max', choices=['avg_max', 'avg', 'max'],
                        help='Visual retrieval feature: concatenate average and max pooling (default), or use one alone.')
    parser.add_argument('--vlm_action_mode', default='text', type=str, choices=['auto', 'text', 'vla'])
    parser.add_argument('--prompt_with_ego_state', default=False, action='store_true',
                        help="Append ego speed (m/s) and heading (yaw, degrees) to the VLM user prompt.")
    parser.add_argument('--reset_target_vlm_to_source_each_round', action='store_true',
                        help='Start every target VLM fine-tuning round from the saved source VLM; default: continue from the previous merged VLM.')
    parser.add_argument('--save_target_vlm_weights', default=False, action='store_true',
                        help='Merge and save every target VLM fine-tuning result as buffer/model_1, model_2, ...')
    parser.add_argument('--save_target_lora_weights', default=False, action='store_true',
                        help='Save each target VLM LoRA adapter separately as buffer/lora_1, lora_2, ...')
    parser.add_argument('--overwrite_target_vlm_weights', default=False, action='store_true',
                        help='Merge each target VLM fine-tuning result into one reusable buffer/model_latest directory.')
    parser.add_argument('--retrieval_similarity_threshold', default=0.93, type=float,
                        help='Minimum visual/task similarity used when retrieving rehearsal memories.')
    parser.add_argument('--memory_merge_similarity_threshold', default=0.96, type=float,
                        help='Similarity threshold used to merge/deduplicate features when writing memory.')
    parser.add_argument('--sequential_source_training', default=True, action='store_true')
    parser.add_argument('--source_mix_window', default=2, type=int)
    parser.add_argument('--vlm_intervention', default=True, action='store_true')
    parser.add_argument('--disable_vlm_intervention', default=False, action='store_true')
    parser.add_argument('--vlm_intervention_warmup', default=0, type=int)
    parser.add_argument('--vlm_intervention_start_prob', default=0.0, type=float)
    parser.add_argument('--vlm_intervention_end_prob', default=0.0, type=float)
    parser.add_argument('--vlm_intervention_decay_steps', default=1000, type=int)
    parser.add_argument('--target_vlm_mix_start_ratio', default=0.0, type=float)
    parser.add_argument('--target_vlm_mix_end_ratio', default=0.0, type=float)
    parser.add_argument('--target_vlm_mix_decay_steps', default=30000, type=int)
    args = parser.parse_args()
    if args.save_target_vlm_weights and args.overwrite_target_vlm_weights:
        parser.error('Choose only one target VLM weight-saving mode')
    if args.fixed_rehearsal_ratio is not None and not 0.0 <= args.fixed_rehearsal_ratio <= 1.0:
        parser.error('--fixed_rehearsal_ratio must be in [0, 1]')
    if args.source_critic_warmup_steps < 0:
        parser.error('--source_critic_warmup_steps must be non-negative')
    if args.critic_replay_mode == 'source_only':
        if args.loss_type in {'value', 'expert'}:
            parser.error('--critic_replay_mode source_only requires rehearsal-enabled training')
        if args.memory_ablation not in {'both', 'source_only'}:
            parser.error('--critic_replay_mode source_only requires source memory (--memory_ablation both or source_only)')
    elif args.critic_replay_mode == 'source_warmup':
        if args.loss_type in {'value', 'expert'}:
            parser.error('--critic_replay_mode source_warmup requires rehearsal-enabled training')
        if args.source_critic_warmup_steps <= 0:
            parser.error('--critic_replay_mode source_warmup requires --source_critic_warmup_steps > 0')
        if args.memory_ablation not in {'both', 'source_only'}:
            parser.error('--critic_replay_mode source_warmup requires source memory (--memory_ablation both or source_only)')
    elif args.source_critic_warmup_steps > 0:
        parser.error('--source_critic_warmup_steps is only valid with --critic_replay_mode source_warmup')
    if args.source_replay_selection == 'relevance' and args.memory_ablation == 'none':
        parser.error('--source_replay_selection relevance requires a non-empty memory_ablation mode')
    if args.source_replay_selection == 'uniform' and args.memory_ablation != 'none':
        parser.error('--source_replay_selection uniform requires --memory_ablation none')
    if args.source_replay_selection in {'uniform_matched', 'uniform_no_retrieval'} and args.memory_ablation != 'both':
        parser.error('--source_replay_selection uniform_matched/uniform_no_retrieval requires --memory_ablation both')
    if args.target_memory_replay_only and (
            args.source_replay_selection != 'relevance' or args.memory_ablation != 'both'
            or args.loss_type in {'value', 'expert'}):
        parser.error('--target_memory_replay_only requires relevance replay, both memories, '
                     'and rehearsal-enabled training')
    if not 0.0 <= args.retrieval_similarity_threshold <= 1.0:
        parser.error('--retrieval_similarity_threshold must be in [0, 1]')
    if not 0.0 <= args.memory_merge_similarity_threshold <= 1.0:
        parser.error('--memory_merge_similarity_threshold must be in [0, 1]')
    if not 0 <= args.quantile < 100:
        parser.error('--quantile must be in [0, 100)')
    if args.source_data_len is not None and args.source_data_len <= 0:
        parser.error('--source_data_len must be positive')
    if any(step <= 0 for step in args.vlm_ft_eval_steps):
        parser.error('--vlm_ft_eval_steps values must be positive')
    
    args.image_size = 128
    args.image_crop_size = 128
    if args.source_data_len is None:
        args.source_data_len = args.data_len
    if args.target_data_len is None:
        args.target_data_len = args.data_len
    args.vlm_intervention = args.vlm_intervention and not args.disable_vlm_intervention
    return args


def resolve_training_steps(args):
    if args.source_steps_per_task is not None:
        args.source_steps = args.source_steps_per_task * len(args.source_tasks)
    else:
        args.source_steps_per_task = args.source_steps // len(args.source_tasks)

    if args.target_steps is None:
        args.target_steps = max(0, args.num_train_steps - args.source_steps)

    args.total_train_steps = args.source_steps + args.target_steps
    return args


def get_active_source_tasks(source_tasks, source_task_steps, source_step_quota):
    return [task for task in source_tasks if source_task_steps[task] < source_step_quota]


def reset_source_ft_progress(source_ft_progress, active_tasks):
    for task in active_tasks:
        source_ft_progress[task] = 0


def load_source_policy_for_target(target_agent, model_dir, source_tasks, checkpoint='best'):
    try:
        if checkpoint == 'best':
            target_agent.load_best(model_dir, source_tasks)
        else:
            target_agent.load_latest(model_dir, source_tasks)
        print(f"========== Loaded target policy init from source {checkpoint} checkpoints: "
              f"{source_tasks} (model_dir={model_dir}) ==========")
        return checkpoint
    except Exception as exc:
        if checkpoint == 'best':
            print(f"========== Source best checkpoints unavailable ({exc}); fallback to latest ==========")
            target_agent.load_latest(model_dir, source_tasks)
            print(f"========== Loaded target policy init from source latest checkpoints: "
                  f"{source_tasks} (model_dir={model_dir}) ==========")
            return 'latest'
        raise


def get_source_policy_dir(args, task_name, task_index):
    source_policy_dirs = getattr(args, 'source_policy_dirs', []) or []
    if not source_policy_dirs:
        return None
    if task_index < len(source_policy_dirs):
        return source_policy_dirs[task_index]
    raise ValueError(
        f"--source_policy_dirs has {len(source_policy_dirs)} entries, "
        f"but --source_tasks has at least {task_index + 1}: missing policy dir for {task_name}"
    )


def load_quick_source_policy(source_agent, policy_dir, task_name):
    if not policy_dir:
        print(f"========== Quick source rollout: no pretrained policy for {task_name}; use random init ==========")
        return
    if not os.path.isdir(policy_dir):
        raise FileNotFoundError(f"Source policy dir does not exist for {task_name}: {policy_dir}")
    try:
        source_agent.load_best(policy_dir, task_name)
        print(f"========== Quick source rollout: loaded best policy for {task_name} from {policy_dir} ==========")
    except Exception as exc:
        actor_path = os.path.join(policy_dir, f"actor_best_{task_name}.pt")
        if not os.path.exists(actor_path):
            raise
        source_agent.actor.load_state_dict(torch.load(actor_path, map_location=source_agent.device), strict=False)
        print(
            f"========== Quick source rollout: fallback to actor-only load for {task_name} "
            f"from {actor_path} (reason: {exc}) =========="
        )


def build_sequential_source_schedule(source_tasks, mix_window):
    schedule = []
    if not source_tasks:
        return schedule
    for index in range(max(1, mix_window)):
        if index % 2 == 0:
            schedule.extend(source_tasks)
        else:
            schedule.extend(list(reversed(source_tasks)))
    return schedule


def append_to_csv(step, episode_reward, filename='episode_rewards.csv'):
    if not os.path.exists(filename):
        with open(filename, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['Step', 'Value'])
    with open(filename, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([step, episode_reward])


def append_episode_result(filename, episode_reward, episode_distance, info):
    """Match experimental_results/data/carla: ER,DD,reason, without a header."""
    with open(filename, mode='a', newline='', encoding='utf-8') as file:
        csv.writer(file).writerow([
            episode_reward, episode_distance, info.get('reason_each_episode_ended', '')
        ])


def set_vlm_data_len(VLM_agent, data_len):
    if VLM_agent is None:
        return
    if hasattr(VLM_agent, 'fine_agent') and hasattr(VLM_agent.fine_agent, 'data_len'):
        VLM_agent.fine_agent.data_len = int(data_len)


def evaluate_vlm_on_target(env, VLM_agent, args, L, res_dir, num_episodes=20):
    episode_returns = []
    csv_path = os.path.join(res_dir, f"{args.target_task}_{args.seed}_vlm_source_ft_eval.csv")
    txt_path = os.path.join(res_dir, f"{args.target_task}_{args.seed}_vlm_source_ft_eval.txt")
    if not os.path.exists(csv_path):
        with open(csv_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['Episode', 'Return'])

    print(
        f"========== Target VLM Inference Eval: task={args.target_task}, "
        f"episodes={num_episodes}, vlm_freq=1 =========="
    )
    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0.0
        episode_distance = 0.0
        episode_step = 0

        while not done:
            vlm_obs = info['vlm_rgb']
            with torch.no_grad():
                VLM_action, _, _ = VLM_agent.select_action(
                    vlm_obs, episode_step, args.seed, env.scenarios,
                    ego_state=ego_state_from_info(info)
                )
            VLM_action = canonicalize_vlm_action(VLM_action)
            obs, reward, done, info = env.step(VLM_action)
            episode_reward += reward
            episode_distance += info['distance']
            episode_step += 1

        append_episode_result(txt_path, episode_reward, episode_distance, info)
        episode_returns.append(float(episode_reward))
        print(f"[VLM target eval] episode={episode}, return={episode_reward:.4f}")
        L.log(f'eval_vlm/{args.target_task}/episode_return', episode_reward, episode)
        with open(csv_path, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([episode, episode_reward])

    print("========== Target VLM Inference Returns ==========")
    for episode, episode_return in enumerate(episode_returns):
        print(f"episode {episode}: {episode_return:.4f}")
    print(
        f"mean={np.mean(episode_returns):.4f}, "
        f"std={np.std(episode_returns):.4f}, "
        f"best={np.max(episode_returns):.4f}"
    )
    return episode_returns


def vlm_intervention_prob(args, phase_step):
    warmup_steps = max(args.init_steps, args.vlm_intervention_warmup)
    if (not args.vlm_intervention) or phase_step < warmup_steps:
        return 0.0
    decay_steps = max(1, args.vlm_intervention_decay_steps)
    progress = min(1.0, max(0.0, (phase_step - warmup_steps) / decay_steps))
    return max(0.0, min(1.0,
        args.vlm_intervention_start_prob
        + progress * (args.vlm_intervention_end_prob - args.vlm_intervention_start_prob)
    ))


def target_vlm_mix_ratio(args, phase_step):
    if phase_step < args.vlm_intervention_warmup:
        return 0.0
    decay_steps = max(1, args.target_vlm_mix_decay_steps)
    progress = min(1.0, max(0.0, (phase_step - args.vlm_intervention_warmup) / decay_steps))
    return max(0.0, min(1.0,
        args.target_vlm_mix_start_ratio
        + progress * (args.target_vlm_mix_end_ratio - args.target_vlm_mix_start_ratio)
    ))


def _as_batched_float_tensor(array, device):
    return torch.as_tensor(array, dtype=torch.float32, device=device).unsqueeze(0)


def choose_vlm_intervention_action(
        rl_action, vlm_action, args, phase_step,
        allow_vlm_candidate, L=None, log_step=None, log_prefix='train/vlm_intervention'
):
    rl_action = canonicalize_vlm_action(rl_action)
    vlm_action = canonicalize_vlm_action(vlm_action, fallback=rl_action)
    stats = {
        'prob': vlm_intervention_prob(args, phase_step),
        'executed': 0.0,
        'candidate': float(allow_vlm_candidate),
    }

    should_try = (
        # allow_vlm_candidate and 
        stats['prob'] > 0.0
        and np.random.rand() < stats['prob']
    )

    execute_action = rl_action
    executed = False
    if should_try:
        execute_action = vlm_action
        execute_action = canonicalize_vlm_action(execute_action, fallback=vlm_action)
        executed = True
        stats['executed'] = 1.0

    if L is not None and log_step is not None:
        for key, value in stats.items():
            L.log(f'{log_prefix}/{key}', value, log_step)

    if executed:
        return execute_action, 'vlm', stats
    return rl_action, 'rl', stats


def evaluate(env, args, agent, video, num_episodes, L, do_carla_metrics=False,
             res_dir="", env_name2id=None, scenario_name="", checkpoint_step=None):
    all_ep_rewards = []
    step_suffix = "" if checkpoint_step is None else f"_step{checkpoint_step}"
    eval_metrics_path = os.path.join(
        res_dir, f"{scenario_name}_{args.seed}_eval_metrics{step_suffix}.csv"
    )
    episode_txt_path = os.path.join(
        res_dir, f"{scenario_name}_{args.seed}_eval_step{checkpoint_step if checkpoint_step is not None else 'final'}.txt"
    )
    if do_carla_metrics and not os.path.exists(eval_metrics_path):
        with open(eval_metrics_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "episode", "distance_sum", "mean_abs_steer", "mean_brake",
                "crash_intensity_sum", "episode_return", "environment_steps", "termination_reason"
            ])
    for i in range(num_episodes):
        dist_driven_this_episode = 0.
        crash_intensity_sum = 0.
        abs_steer_sum = 0.
        brake_sum = 0.
        environment_steps = 0
        obs, info = env.reset()
        video.init(enabled=True)
        done = False
        episode_reward = 0
        while not done:
            with utils.eval_mode(agent):
                task_emd = np.array([env_name2id[env.scenarios]], np.int32)
                action = agent.select_action(obs, task_emd)
            next_obs, reward, done, info = env.step(action)
            obs = next_obs
            dist_driven_this_episode += info['distance']
            if do_carla_metrics:
                crash_intensity_sum += info['crash_intensity']
                abs_steer_sum += abs(info['steer'])
                brake_sum += info['brake']
                environment_steps += 1
            video.record(env)
            episode_reward += reward

        if do_carla_metrics:
            with open(eval_metrics_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    i,
                    dist_driven_this_episode,
                    abs_steer_sum / max(1, environment_steps),
                    brake_sum / max(1, environment_steps),
                    crash_intensity_sum,
                    episode_reward,
                    environment_steps,
                    info['reason_each_episode_ended'],
                ])
        append_episode_result(
            episode_txt_path, episode_reward, dist_driven_this_episode, info
        )

        all_ep_rewards.append(episode_reward)
        video.save(f'{scenario_name}{step_suffix}_{i}.mp4')

    mean_ep_reward = np.mean(all_ep_rewards)
    best_ep_reward = np.max(all_ep_rewards)
    std_ep_reward = np.std(all_ep_rewards, ddof=1) if len(all_ep_rewards) > 1 else 0.0
    step_label = "best" if checkpoint_step is None else str(checkpoint_step)
    print(f"Scenario {scenario_name} @ {step_label} target steps - Mean: {mean_ep_reward:.2f}, "
          f"Std: {std_ep_reward:.2f}, Best: {best_ep_reward:.2f}")
    summary_path = os.path.join(res_dir, f"{scenario_name}_{args.seed}_eval_summary.csv")
    if not os.path.exists(summary_path):
        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["target_step", "mean", "std", "best", "episodes"])
    with open(summary_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            step_label, mean_ep_reward, std_ep_reward, best_ep_reward, num_episodes
        ])


def make_agent(obs_shape, action_shape, args, device, added_encode_modal):
    agent = MYAgent(
        obs_shape=obs_shape,
        action_shape=action_shape,
        device=device,
        hidden_dim=args.hidden_dim,
        discount=args.discount,
        init_temperature=args.init_temperature,
        alpha_lr=args.alpha_lr,
        alpha_beta=args.alpha_beta,
        actor_lr=args.actor_lr,
        actor_beta=args.actor_beta,
        actor_log_std_min=args.actor_log_std_min,
        actor_log_std_max=args.actor_log_std_max,
        actor_update_freq=args.actor_update_freq,
        encoder_stride=args.encoder_stride,
        critic_lr=args.critic_lr,
        critic_beta=args.critic_beta,
        critic_tau=args.critic_tau,
        critic_target_update_freq=args.critic_target_update_freq,
        encoder_type=args.encoder_type,
        encoder_feature_dim=args.encoder_feature_dim,
        encoder_lr=args.encoder_lr,
        encoder_tau=args.encoder_tau,
        decoder_type=args.decoder_type,
        decoder_lr=args.decoder_lr,
        decoder_update_freq=args.decoder_update_freq,
        decoder_weight_lambda=args.decoder_weight_lambda,
        transition_model_type=args.transition_model_type,
        num_layers=args.num_layers,
        num_filters=args.num_filters,
        added_encode_modal=added_encode_modal,
        use_mtsac=False,
        use_mhsac=False,
        vlm_loss_weight=args.vlm_loss_weight,
        num_tasks=3
    )
    if args.load_encoder:
        encoder_dict = torch.load(args.load_encoder)
        encoder_dict = {k[8:]: v for k, v in encoder_dict.items() if 'encoder.' in k}
        agent.actor.encoder.load_state_dict(encoder_dict)
        agent.critic.encoder.load_state_dict(encoder_dict)
    print("--------------------loss_type:", args.loss_type)
    return agent


def make_env(args, scenario, port, traffic_manager_port):
    weather_transfer = args.source_weather_preset is not None or args.target_weather_preset is not None
    if weather_transfer:
        from carla_env.carla_env_differ_weather import CarlaEnv as WeatherCarlaEnv
        env_class = WeatherCarlaEnv
    else:
        env_class = CarlaEnv
    env_kwargs = dict(
        render_display=args.render,
        display_text=args.render,
        changing_weather_speed=0.1,
        rl_image_size=args.image_size,
        max_episode_steps=1000,
        frame_skip=args.action_repeat,
        port=port,
        trafficManagerPort=traffic_manager_port,
        scenarios=scenario,
        target_steps_per_switch=args.target_steps_per_switch,
        vlm_use=True,
        multi_task=False
    )
    if weather_transfer:
        env_kwargs['weather_preset'] = args.source_weather_preset or 'CloudyNoon'
    env = env_class(**env_kwargs)
    if args.encoder_type.startswith('pixel'):
        env = utils.FrameStack_Carla(env, k=args.frame_stack)
    return env


def ego_state_from_info(info):
    if not info or 'selected_ego_velocity' not in info or 'ego_orientation' not in info:
        return None
    return float(info['selected_ego_velocity']), float(info['ego_orientation'])


def make_mixed_buffer(env, args, device, should_use_rehearsal, should_vlm_buffer):
    return utils.MultiTaskReplayBuffer(
        obs_shape=env.observation_space.shape,
        action_shape=env.action_space.shape,
        capacity=args.replay_buffer_capacity,
        batch_size=args.batch_size,
        device=device,
        num_tasks=len(args.source_tasks) + 1,
        env_name="carla",
        Loss_type=args.loss_type,
        should_use_rehearsal=should_use_rehearsal,
        should_vlm_buffer=should_vlm_buffer,
        retrieval_similarity_threshold=args.retrieval_similarity_threshold,
        memory_merge_similarity_threshold=args.memory_merge_similarity_threshold
    )


def make_source_buffer(env, args, device, should_use_rehearsal):
    return utils.MultiTaskReplayBuffer(
        obs_shape=env.observation_space.shape,
        action_shape=env.action_space.shape,
        capacity=args.replay_buffer_capacity,
        batch_size=args.batch_size,
        device=device,
        num_tasks=1,
        env_name="carla",
        Loss_type=args.loss_type,
        should_use_rehearsal=should_use_rehearsal,
        should_vlm_buffer=False,
        retrieval_similarity_threshold=args.retrieval_similarity_threshold,
        memory_merge_similarity_threshold=args.memory_merge_similarity_threshold
    )


def preload_uniform_source_replay(replay_buffer, source_tasks, clear_memory=True):
    """Copy only configured source-task entries into uniform rehearsal replay."""
    memory = getattr(getattr(replay_buffer, 'memory', None), 'memory', None)
    if not memory:
        raise RuntimeError('Uniform source replay requires a non-empty restored source memory')

    source_tasks = set(source_tasks)
    source_indices = [
        idx for idx, task_name in enumerate(memory['task_names'])
        if task_name in source_tasks
    ]
    if not source_indices:
        raise RuntimeError(
            f'Uniform source replay found no entries for source tasks {sorted(source_tasks)}'
        )
    excluded_count = len(memory['task_names']) - len(source_indices)
    for idx in source_indices:
        replay_buffer.add_to_rehearsal(
            memory['obs'][idx], memory['rl_actions'][idx], memory['vlm_actions'][idx],
            memory['rewards'][idx], memory['next_obs'][idx], memory['not_dones'][idx],
            memory['task_names'][idx], 1.0,
        )

    if clear_memory:
        replay_buffer.memory.clear()
        replay_buffer.memory_count = 0
        replay_buffer.last_sim_value = 0.0
    print(
        '========== Uniform source replay pool loaded: '
        f'{len(source_indices)} source transitions; '
        f'{excluded_count} non-source entries excluded =========='
    )
    return len(source_indices)


def main():
    args = parse_args()
    if args.source_vlm_only and len(args.source_tasks) != 1:
        raise ValueError('--source_vlm_only requires exactly one --source_tasks entry.')
    if args.source_vlm_only and len(args.source_policy_dirs) != 1:
        raise ValueError('--source_vlm_only requires exactly one --source_policy_dirs entry.')
    if args.source_vlm_only and args.resume:
        raise ValueError('--source_vlm_only builds a new source VLM and cannot be combined with --resume.')
    if args.source_build_only:
        if args.resume or args.source_vlm_only:
            raise ValueError('--source_build_only cannot be combined with --resume or --source_vlm_only.')
        if args.target_steps != 0:
            raise ValueError('--source_build_only requires --target_steps 0.')
        if args.source_steps_per_task <= 0 or args.source_ft_tail_steps <= 0:
            raise ValueError('--source_build_only requires positive source collection and fine-tuning windows.')
        if args.source_vlm_start_steps >= args.source_steps_per_task:
            raise ValueError('--source_vlm_start_steps must precede the end of each source rollout.')
        if len(args.source_policy_dirs) != len(args.source_tasks):
            raise ValueError('--source_build_only requires one --source_policy_dirs entry per source task.')
    args.replay_buffer_capacity = 100000
    args = resolve_training_steps(args)
    if getattr(args, 'resume', False):
        args.source_steps = 0
        args.total_train_steps = args.target_steps
        print(
            "========== Resume target step offset enabled: "
            f"target steps run from 0 to {args.total_train_steps} =========="
        )
    args.source_vlm_start_steps = getattr(args, 'source_vlm_start_steps', 50000)
    if args.project_name == "None":
        print("Please set correct project_name!!!")
        sys.exit()

    utils.set_seed_everywhere(args.seed)
    args.task_name = list(args.source_tasks) + [args.target_task]
    work_dir = args.work_dir + '_' + f"seed_{args.seed}_{args.project_name}_" + time.strftime("%Y-%m-%d-%H-%M-%S") + "_mp"
    utils.make_dir(work_dir)
    video_dir = utils.make_dir(os.path.join(work_dir, 'video'))
    model_dir = utils.make_dir(os.path.join(work_dir, 'model'))
    buffer_dir = utils.make_dir(os.path.join(work_dir, 'buffer'))
    utils.make_dir(os.path.join(buffer_dir, 'images'))
    utils.make_dir(os.path.join(buffer_dir, 'output'))
    utils.make_dir(os.path.join(buffer_dir, 'model'))
    source_memory_dir = utils.make_dir(os.path.join(buffer_dir, 'memory_source'))
    target_memory_dir = utils.make_dir(os.path.join(buffer_dir, 'memory_target'))
    res_dir = utils.make_dir(os.path.join(work_dir, 'res_dir'))
    video = VideoRecorder(video_dir if args.save_video else None)
    terminal_log = open(os.path.join(work_dir, 'terminal.log'), 'a', buffering=1, encoding='utf-8')
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(original_stdout, terminal_log)
    sys.stderr = Tee(original_stderr, terminal_log)
    print(f"========== Terminal output mirrored to {terminal_log.name} ==========")

    with open(os.path.join(work_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, sort_keys=True, indent=4)

    assert torch.cuda.is_available(), 'must have cuda enabled'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.loss_type != "value" and args.loss_type != "expert":
        resume_vlm_path = None
        if getattr(args, 'resume', False) and not args.disable_source_vlm_init:
            resume_vlm_path = utils.find_latest_merged_model_path(
                getattr(args, 'resume_vlm_path', '') or buffer_dir
            )
        if getattr(args, 'resume', False):
            print(f"========== Resume VLM path resolved: {resume_vlm_path} ==========")
            if not resume_vlm_path and not args.disable_source_vlm_init:
                raise FileNotFoundError(
                    "Resume was requested, but no merged VLM checkpoint was found under "
                    f"{getattr(args, 'resume_vlm_path', '')!r}. "
                    "Expected model_source, model, or model_<N> with a Hugging Face config/checkpoint."
                )
        vlm_model_name = "Qwen" if args.vlm_model == "qwen" else "llava"
        lora_save_kwargs = ({"save_target_lora_weights": True}
                            if args.save_target_lora_weights else {})
        VLM_agent = VLM_Agent(device, res_dir, args.data_len, buffer_dir, args.seed, args.project_name, vlm_model_name,
                              ft=bool(resume_vlm_path), weight_path=resume_vlm_path or "",
                              action_mode=args.vlm_action_mode,
                              prompt_with_ego_state=args.prompt_with_ego_state,
                              save_target_vlm_weights=args.save_target_vlm_weights,
                              overwrite_target_vlm_weights=args.overwrite_target_vlm_weights,
                              qwen_backbone=args.qwen_backbone,
                              visual_pool_mode=args.visual_pool_mode,
                              reset_target_vlm_to_source_each_round=args.reset_target_vlm_to_source_each_round,
                              **lora_save_kwargs)
        should_use_rehearsal = True
        should_vlm_buffer = True
    else:
        VLM_agent = None
        should_use_rehearsal = False
        should_vlm_buffer = False
    
    eval_port = args.port
    eval_tm_port = args.trafficManagerPort

    ref_env = make_env(args, args.source_tasks[0], eval_port, eval_tm_port)
    replay_buffer = make_mixed_buffer(ref_env, args, device, should_use_rehearsal, should_vlm_buffer)
    source_periodic_buffer = make_mixed_buffer(ref_env, args, device, should_use_rehearsal, should_vlm_buffer)
    reference_agent = make_agent(ref_env.observation_space.shape, ref_env.action_space.shape, args, device, None)
    L = Logger(work_dir, use_tb=args.save_tb)

    if should_vlm_buffer:
        for scenario in list(args.source_tasks) + [args.target_task]:
            replay_buffer.vlm_buffer.add_task(scenario)
            source_periodic_buffer.vlm_buffer.add_task(scenario)

    source_memory_snapshot_path = None
    source_vlm_buffer_snapshot_path = None
    source_cache_metadata_value = source_cache_metadata(
        args, ref_env.observation_space.shape, ref_env.action_space.shape
    ) if args.source_trajectory_cache_dir else None

    print("========== Source Evaluation Skipped ==========")

    if (not getattr(args, 'resume', False)) and getattr(args, 'sequential_source_training', True):
        print("========== Sequential Source Training Enabled ==========")
        source_cache_hit = (
            bool(args.source_trajectory_cache_dir)
            and not args.refresh_source_trajectory_cache
            and load_source_trajectory_cache(
                args.source_trajectory_cache_dir, source_cache_metadata_value,
                replay_buffer, model_dir,
            )
        )
        env = ref_env
        for task_index, task_name in enumerate(args.source_tasks):
            if source_cache_hit:
                print("========== Source rollout skipped; cached trajectories will be fine-tuned ==========")
                break
            print(f"========== Sequential Source Task: {task_name} ({task_index + 1}/{len(args.source_tasks)}) ==========")
            if task_index > 0:
                if args.source_weather_preset is not None:
                    env.change_scene(task_name, weather_preset=args.source_weather_preset)
                else:
                    env.change_scene(task_name)
            task_emd = np.array([carla_env_name2id[task_name]], np.int32)
            source_agent = make_agent(env.observation_space.shape, env.action_space.shape, args, device, None)
            load_quick_source_policy(source_agent, get_source_policy_dir(args, task_name, task_index), task_name)
            source_buffer = make_source_buffer(env, args, device, should_use_rehearsal=False)
            source_logger = L
                
            obs, info = env.reset()
            done = False
            episode_reward = 0.0
            episode_distance = 0.0
            episode_step = 0
            global_step = 0
            episode = 0
            start_time = time.time()
            source_ft_progress = 0
            use_action_loss = False
            VLM_action = canonicalize_vlm_action([0.0, 1.0])
            vis_feat = torch.rand(2048, device=device)
            task_feat = torch.rand(2048, device=device)

            while global_step < args.source_steps_per_task:
                if done:
                    if global_step > 0:
                        L.log('train/duration', time.time() - start_time, global_step)
                        start_time = time.time()
                        source_buffer.cal_return(args.discount)
                        if args.loss_type != "value" and args.loss_type != "expert" and global_step > args.source_vlm_start_steps:
                            source_periodic_buffer.cal_return(args.discount)
                        replay_buffer.cal_return(args.discount)
                    if args.save_model:
                        source_agent.save_best(model_dir, episode_reward, task_name)
                    L.log(f'train/{task_name}/episode_reward', episode_reward, global_step)
                    L.log('train/episode_reward', episode_reward, global_step)
                    L.log('train/task_name', carla_env_name2id[task_name], global_step)
                    L.log('train/episode', episode, global_step)
                    append_to_csv(global_step, episode_reward, os.path.join(res_dir, f"{task_name}_{args.seed}.csv"))
                    if global_step > 0:
                        L.dump(global_step)
                    obs, info = env.reset()
                    done = False
                    episode_reward = 0.0
                    episode_distance = 0.0
                    episode_step = 0
                    episode += 1
    
                source_vlm_enabled = (
                    args.loss_type != "value" and args.loss_type != "expert"
                    and global_step >= args.source_vlm_start_steps
                )
                source_periodic_ft_cache_enabled = (
                    source_vlm_enabled
                    and global_step < max(
                        args.source_vlm_start_steps,
                        args.source_steps_per_task - args.source_ft_tail_steps
                    )
                )
                source_ft_cache_enabled = (
                    source_vlm_enabled
                    and global_step >= max(
                        args.source_vlm_start_steps,
                        args.source_steps_per_task - args.source_ft_tail_steps
                    )
                )
                with utils.eval_mode(source_agent):
                    RL_action = source_agent.select_action(obs, task_emd)
                # Source collection is expert-only. The source VLM is fine-tuned
                # after collection, so querying the base VLM here is unnecessary.
                VLM_action = canonicalize_vlm_action(RL_action)

                next_obs, reward, done, next_info = env.step(RL_action)
                done_bool = 0 if episode_step + 1 == env._max_episode_steps else float(done)
                source_buffer.add(
                    obs, RL_action, VLM_action, reward, reward, next_obs, done_bool,
                    info['vlm_rgb'], task_name,
                    vis_feat, task_feat,
                    global_step, 0, use_action_loss,
                    ego_state=ego_state_from_info(info)
                )
                if source_periodic_ft_cache_enabled:
                    source_periodic_buffer.add(
                        obs, RL_action, VLM_action, reward, reward, next_obs, done_bool,
                        info['vlm_rgb'], task_name,
                        vis_feat, task_feat,
                        global_step, 0, use_action_loss,
                        ego_state=ego_state_from_info(info)
                    )
                if source_ft_cache_enabled:
                        replay_buffer.add(
                            obs, RL_action, VLM_action, reward, reward, next_obs, done_bool,
                            info['vlm_rgb'], task_name,
                            vis_feat, task_feat,
                            global_step, 0, use_action_loss,
                            ego_state=ego_state_from_info(info)
                        )
                obs = next_obs
                info = next_info
                episode_reward += reward
                episode_distance += info['distance']
                if done:
                    append_episode_result(
                        os.path.join(res_dir, f"{task_name}_{args.seed}.txt"),
                        episode_reward, episode_distance, info,
                    )
                episode_step += 1
                global_step += 1
                use_action_loss = False

            source_buffer.cal_return(args.discount)
            if args.loss_type != "value" and args.loss_type != "expert" and global_step > args.source_vlm_start_steps:
                source_periodic_buffer.cal_return(args.discount)
            source_ft_tail_start = max(
                args.source_vlm_start_steps,
                args.source_steps_per_task - args.source_ft_tail_steps
            )
            if args.loss_type != "value" and args.loss_type != "expert" and global_step > source_ft_tail_start:
                replay_buffer.cal_return(args.discount)
            source_agent.save_best(model_dir, episode_reward, task_name)
            source_agent.save_latest(model_dir, task_name)
            append_to_csv(global_step, episode_reward, os.path.join(res_dir, f"{task_name}_{args.seed}.csv"))

        if args.source_trajectory_cache_dir and not source_cache_hit:
            save_source_trajectory_cache(
                args.source_trajectory_cache_dir, source_cache_metadata_value,
                replay_buffer, model_dir,
            )
        source_ft_tail_start = max(
            args.source_vlm_start_steps,
            args.source_steps_per_task - args.source_ft_tail_steps
        )
        print(
            "========== Source VLM FT candidate window: "
            f"[{source_ft_tail_start}, {args.source_steps_per_task}) "
            f"per task, tail_steps={args.source_ft_tail_steps} =========="
        )
        if (
            args.loss_type != "value" and args.loss_type != "expert"
            and args.source_steps_per_task > source_ft_tail_start
            and len(replay_buffer) > 0
        ):
            source_filter_ok = replay_buffer.filter_experience(
                VLM_agent, reference_agent, L, args.source_steps, args.seed,
                quantile=args.quantile, data_per_task=None,
                current_task_ratio=1.0 / max(1, len(args.source_tasks)),
                res_dir=buffer_dir, ft_count=0, cur_task_name=args.source_tasks[0],
                Loss_type=args.loss_type, warning_up=1, mode="cached_proportional",
                exact_quantile_count=True,
            )
            if source_filter_ok is True:
                VLM_agent.set_training_stage("source")
                VLM_agent.create_json()
                VLM_agent.train_model()
                if args.loss_type == 'similarity':
                    replay_buffer.train_memory(args.source_steps, L, args.source_tasks[0], VLM_agent)
                    source_memory_snapshot_path = utils.save_memory_snapshot_if_available(
                        replay_buffer, source_memory_dir, args.source_steps, stage='source'
                    )
                source_vlm_buffer_snapshot_path = utils.save_vlm_buffer_snapshot_if_available(
                    replay_buffer, buffer_dir, args.source_steps, stage='source'
                )
                replay_buffer.reset_ft_data()
                VLM_agent.reset_data()
        if args.loss_type == 'similarity':
            source_vlm_model_path = utils.find_latest_merged_model_path(buffer_dir)
            if not source_vlm_model_path or os.path.basename(source_vlm_model_path) != 'model_source':
                raise RuntimeError('Source VLM fine-tuning did not produce buffer/model_source')
            if len(replay_buffer.memory) == 0:
                raise RuntimeError('Source memory is empty after source VLM fine-tuning')
            if not source_memory_snapshot_path or not os.path.exists(source_memory_snapshot_path):
                raise RuntimeError('Source memory snapshot was not saved')
            print(
                '========== Source artifacts verified: '
                f'vlm={source_vlm_model_path}, memory_entries={len(replay_buffer.memory)}, '
                f'memory_snapshot={source_memory_snapshot_path} =========='
            )
        print("========== Source Sequential Training Finished ==========")
    elif getattr(args, 'resume', False):
        print("========== Resume target training: source stage skipped ==========")

    if args.source_vlm_only or args.source_build_only:
        source_vlm_model_path = os.path.join(buffer_dir, 'model_source')
        if not os.path.isfile(os.path.join(source_vlm_model_path, 'config.json')):
            raise RuntimeError(
                f'Source VLM was not saved correctly: {source_vlm_model_path}'
            )
        print(
            "========== Source build complete: "
            f"tasks={args.source_tasks}, weather={args.source_weather_preset}, "
            f"model={source_vlm_model_path}, memory_entries={len(replay_buffer.memory)} =========="
        )
        finish_carla_env(ref_env)
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        terminal_log.close()
        return


    print(f"========== Target Training: {args.target_task} ==========")

    if args.target_weather_preset is not None:
        ref_env.change_scene(args.target_task, weather_preset=args.target_weather_preset)
    else:
        ref_env.change_scene(args.target_task)
    target_env = ref_env
    target_agent = make_agent(target_env.observation_space.shape, target_env.action_space.shape, args, device, None)
    target_agent.track_target_entropy = args.target_ft_filter == 'eddf'

    resume_source_model_dir = utils.find_resume_model_dir(
        getattr(args, 'resume_model_path', '') or getattr(args, 'resume_vlm_path', '') or getattr(args, 'resume_memory_path', '')
    ) if getattr(args, 'resume', False) else None
    init_model_dir = resume_source_model_dir or model_dir

    if not args.disable_source_policy_init and (
            args.target_init_from_source or (getattr(args, 'resume', False) and resume_source_model_dir)):
        load_source_policy_for_target(
            target_agent, init_model_dir, args.source_tasks, args.target_init_checkpoint
        )

    if hasattr(replay_buffer, 'capacity'):
        replay_buffer.capacity = 100000
    if hasattr(replay_buffer, 'rehearsal_capacity'):
        replay_buffer.rehearsal_capacity = 100000
    if hasattr(replay_buffer, 'clear'):
        replay_buffer.clear()
    # Keep the original replay sampling for existing full-experiment scripts.
    replay_buffer.sample_rehearsal_with_replacement = args.matched_replay_controls
    replay_buffer.rehearsal_target_memory_only = args.target_memory_replay_only
    if args.loss_type != "value" and args.loss_type != "expert":
        memory_restore_hint = (
            getattr(args, 'resume_memory_path', '') or source_memory_dir
            if getattr(args, 'resume', False)
            else source_memory_snapshot_path or source_memory_dir
        )
        vlm_buffer_restore_hint = (
            getattr(args, 'resume_vlm_path', '') or buffer_dir
            if getattr(args, 'resume', False)
            else source_vlm_buffer_snapshot_path or buffer_dir
        )
        restore_source_memory = (
            args.source_replay_selection in {'uniform', 'uniform_matched', 'uniform_no_retrieval', 'relevance'}
            and args.memory_ablation != 'target_only'
        )
        if not restore_source_memory:
            restored_memory = None
            print("========== Source memory restore disabled for this ablation ==========")
        else:
            restored_memory = utils.load_memory_snapshot_if_available(
                replay_buffer, memory_restore_hint
            )
            if args.matched_replay_controls and not restored_memory:
                raise FileNotFoundError(
                    f'Source replay was requested, but no memory snapshot was found under {memory_restore_hint}'
                )
            if restored_memory:
                source_task_names = set(args.source_tasks)
                source_memory_count = sum(
                    task_name in source_task_names
                    for task_name in replay_buffer.memory.memory['task_names']
                )
                if args.matched_replay_controls and source_memory_count == 0:
                    raise RuntimeError(
                        f'Restored memory has no entries for source tasks {args.source_tasks}: {restored_memory}'
                    )
                print(f'========== Restored source entries: {source_memory_count} ==========')
        if restored_memory:
            print(f"========== Restored replay memory: {restored_memory} ==========")
            refreshed = replay_buffer.refresh_memory_features(
                VLM_agent, task_names=args.source_tasks
            )
            print(
                "========== Refreshed restored source-memory features with the "
                f"current VLM: {refreshed} entries =========="
            )
            if args.source_replay_selection in {'uniform', 'uniform_matched', 'uniform_no_retrieval'}:
                matched_uniform = args.source_replay_selection != 'uniform'
                preload_uniform_source_replay(
                    replay_buffer, args.source_tasks, clear_memory=not matched_uniform
                )
                if matched_uniform:
                    replay_buffer.disable_retrieval_rehearsal = True
                    if args.source_replay_selection == 'uniform_no_retrieval':
                        replay_buffer.disable_memory_retrieval = True
                        print('========== Uniform source replay: target-time memory retrieval disabled ==========')
                    else:
                        print(
                            '========== Matched uniform replay: memory retrieval is '
                            'guidance-only; replay selection is uniformly random =========='
                        )
        elif args.source_replay_selection in {'uniform', 'uniform_matched', 'uniform_no_retrieval'}:
            raise FileNotFoundError(
                'Uniform source replay was requested, but no source memory snapshot was restored'
            )
        restored_vlm = None
        if not args.disable_source_vlm_init:
            restored_vlm = utils.load_vlm_buffer_snapshot_if_available(
                replay_buffer, vlm_buffer_restore_hint
            )
        if restored_vlm:
            print(f"========== Restored target VLM buffer: {restored_vlm} ==========")
        VLM_agent.reset_ft_count()

    episode, episode_reward, done = 0, 0, True
    step_ft = 0
    start_time = time.time()
    total_rehearsal_steps = 0
    warnming_up = 1
    first_time = False
    use_action_loss = False
    task_name = args.target_task
    env = target_env
    target_vlm_candidates = 0
    target_vlm_executions = 0
    source_memory_cleared = args.memory_ablation in {'target_only', 'none'}
    periodic_eval_steps = sorted({
        int(value) for value in args.periodic_eval_steps
        if 0 < int(value) <= args.target_steps
    })
    periodic_eval_step_set = set(periodic_eval_steps)
    evaluate_vlm_ft_checkpoints = (
        args.evaluate_vlm_ft_checkpoints
        and args.loss_type not in {'value', 'expert'}
    )
    if args.evaluate_periodic_checkpoints and evaluate_vlm_ft_checkpoints:
        raise ValueError('Periodic target-checkpoint evaluation cannot be combined with VLM-FT checkpoint evaluation.')

    for step in range(args.target_steps):
        if done:
            if step > 0:
                L.log('train/duration', time.time() - start_time, step)
                start_time = time.time()
                if hasattr(replay_buffer, 'cal_return'):
                    replay_buffer.cal_return(args.discount)

            if args.save_model:
                target_agent.save_best(model_dir, episode_reward, task_name)

            L.log(f'train/{task_name}/episode_reward', episode_reward, step)
            L.log('train/episode_reward', episode_reward, step)
            L.log('train/task_name', carla_env_name2id[task_name], step)
            L.log('train/episode', episode, step)
            append_to_csv(step, episode_reward, os.path.join(res_dir, f"{task_name}_{args.seed}.csv"))
            if step > 0:
                L.dump(step)

            obs, info = env.reset()
            done = False
            VLM_action = canonicalize_vlm_action([0.0, 1.0])
            episode_reward = 0
            episode_distance = 0.0
            episode_step = 0
            episode += 1
            reward = 0
            vis_feat = torch.rand(2048).to(device)
            task_feat = torch.rand(2048).to(device)

        relative_step = step
        if (
            not source_memory_cleared
            and args.loss_type != "value"
            and args.loss_type != "expert"
            and args.memory_ablation == 'both'
            and args.target_clear_source_memory_step >= 0
            and relative_step >= args.target_clear_source_memory_step
        ):
            source_memory_cleared = utils.clear_task_memories_if_available(
                replay_buffer, args.source_tasks, step=step,
                reason=f"target_relative_step>={args.target_clear_source_memory_step}"
            )
            if source_memory_cleared:
                L.log('train/source_memory_cleared', 1, step)

        task_emd = np.array([carla_env_name2id[task_name]], np.int32)

        if relative_step < args.init_steps:
            RL_action = env.action_space.sample()
            allow_vlm_candidate = False
            if args.loss_type != "value" and args.loss_type != "expert":
                with torch.no_grad():
                    if episode_step % args.vlm_freq == 0:
                        vlm_obs = info['vlm_rgb']
                        VLM_action, vis_feat, task_feat = VLM_agent.select_action(
                            vlm_obs, step, args.seed, env.scenarios,
                            ego_state=ego_state_from_info(info)
                        )
                        VLM_action = canonicalize_vlm_action(VLM_action)
                        if first_time is False:
                            replay_buffer.set_last_vis_feat(vis_feat)
                            first_time = True
                        use_action_loss = True
                        allow_vlm_candidate = True
        else:
            with utils.eval_mode(target_agent):
                RL_action = target_agent.sample_action(obs, task_emd)
            allow_vlm_candidate = False
            if args.loss_type != "value" and args.loss_type != "expert":
                with torch.no_grad():
                    if info is not None and episode_step % args.vlm_freq == 0:
                        vlm_obs = info['vlm_rgb']
                        VLM_action, vis_feat, task_feat = VLM_agent.select_action(
                            vlm_obs, step, args.seed, env.scenarios,
                            ego_state=ego_state_from_info(info)
                        )
                        VLM_action = canonicalize_vlm_action(VLM_action)
                        use_action_loss = True
                        allow_vlm_candidate = True

        RL_action, action_source, vlm_stats = \
            choose_vlm_intervention_action(
                RL_action, VLM_action, args, relative_step,
                allow_vlm_candidate and args.loss_type != "value" and args.loss_type != "expert",
                L=L, log_step=step,
                log_prefix=f'train/target_{task_name}/vlm_intervention'
            )
        target_vlm_candidates += int(vlm_stats['candidate'] > 0.0)
        target_vlm_executions += int(vlm_stats['executed'] > 0.0)
        L.log(f'train/target_{task_name}/vlm_intervention_cumulative/candidates',
              target_vlm_candidates, step)
        L.log(f'train/target_{task_name}/vlm_intervention_cumulative/executions',
              target_vlm_executions, step)
        L.log(f'train/target_{task_name}/vlm_intervention_cumulative/execution_ratio',
              target_vlm_executions / max(1, relative_step + 1), step)
        L.log(f'train/target_{task_name}/vlm_intervention_cumulative/execution_per_candidate',
              target_vlm_executions / max(1, target_vlm_candidates), step)

        if relative_step >= args.init_steps and len(replay_buffer) > 0:
            num_updates = args.init_steps if relative_step == args.init_steps else 1
            for _ in range(num_updates):
                if args.loss_type != "value" and args.loss_type != "expert":
                    target_agent.update(carla_env_name2id[task_name], args.algorithm, replay_buffer, L, step,
                                        Loss_type=args.loss_type, total_rehearsal_steps=total_rehearsal_steps,
                                        ft_count=VLM_agent.get_ft_count(), warnming_up=warnming_up,
                                        rehearsal_step=relative_step,
                                        critic_replay_mode=args.critic_replay_mode,
                                        fixed_rehearsal_ratio=args.fixed_rehearsal_ratio,
                                        source_critic_warmup_steps=args.source_critic_warmup_steps,
                                        guidance_mode=args.guidance_mode,
                                        rehearsal_start_ratio=1.0 if args.matched_replay_controls else 0.9)
                else:
                    target_agent.update(carla_env_name2id[task_name], args.algorithm, replay_buffer, L, step,
                                        Loss_type=args.loss_type, total_rehearsal_steps=total_rehearsal_steps,
                                        ft_count=0, warnming_up=warnming_up,
                                        rehearsal_step=relative_step,
                                        critic_replay_mode=args.critic_replay_mode,
                                        fixed_rehearsal_ratio=args.fixed_rehearsal_ratio,
                                        source_critic_warmup_steps=args.source_critic_warmup_steps,
                                        guidance_mode=args.guidance_mode,
                                        rehearsal_start_ratio=1.0 if args.matched_replay_controls else 0.9)
        next_obs, reward, done, next_info = env.step(RL_action)
        done_bool = 0 if episode_step + 1 == env._max_episode_steps else float(done)
        episode_reward += reward
        episode_distance += next_info['distance']
        if done:
            append_episode_result(
                os.path.join(res_dir, f"{task_name}_{args.seed}.txt"),
                episode_reward, episode_distance, next_info,
            )
        replay_buffer.add(
            obs, canonicalize_vlm_action(RL_action), canonicalize_vlm_action(VLM_action), reward, reward, next_obs, done_bool,
            info['vlm_rgb'], task_name, vis_feat, task_feat, step, total_rehearsal_steps, use_action_loss,
            ego_state=ego_state_from_info(info)
        )
        if args.target_ft_filter == 'eddf' and done:
            replay_buffer.cal_return(args.discount)

        use_action_loss = False
        if args.loss_type != "value" and args.loss_type != "expert":
            z_score_value = args.z_score_value + args.z_score_value * VLM_agent.get_ft_count()
            L.log('train/z_score_value', args.z_score_value, step)
            if relative_step >= args.init_steps and step_ft % z_score_value == 0:
                target_entropy = None
                if args.target_ft_filter == 'eddf':
                    target_entropy = target_agent.target_policy_entropy
                    if target_entropy is None:
                        raise RuntimeError('EDDF requires a target-policy actor update before VLM fine-tuning')
                vlm_mix_ratio = target_vlm_mix_ratio(args, relative_step)
                current_task_ratio = 1.0 - vlm_mix_ratio
                set_vlm_data_len(VLM_agent, args.target_data_len)
                res = replay_buffer.filter_experience(
                    VLM_agent, target_agent, L, step, args.seed,
                    quantile=args.quantile,
                    data_per_task=args.target_data_len,
                    current_task_ratio=current_task_ratio,
                    res_dir=buffer_dir,
                    ft_count=VLM_agent.get_ft_count(),
                    cur_task_name=task_name,
                    Loss_type=args.loss_type,
                    warning_up=warnming_up,
                    mode="cached_proportional",
                    selection_strategy=args.target_ft_filter,
                    entropy=target_entropy,
                )
                L.log('train/target_vlm_mix_ratio', vlm_mix_ratio, step)
                L.log('train/current_task_ratio', current_task_ratio, step)
                if res is True:
                    should_refresh_source_memory = (
                        step > total_rehearsal_steps
                        and args.loss_type == "similarity"
                        and args.memory_ablation in {'both', 'source_only'}
                        and not source_memory_cleared
                    )
                    VLM_agent.set_training_stage("target")
                    VLM_agent.create_json()
                    VLM_agent.train_model()
                    if step > total_rehearsal_steps and args.loss_type == "similarity":
                        if args.memory_ablation in {'both', 'target_only'}:
                            replay_buffer.train_memory(
                                step, L, task_name, VLM_agent, current_task_only=True
                            )
                            utils.save_memory_snapshot_if_available(
                                replay_buffer, target_memory_dir, step, stage='target'
                            )
                        if should_refresh_source_memory:
                            replay_buffer.refresh_memory_features(VLM_agent, task_names=args.source_tasks)
                    replay_buffer.reset_ft_data(align_episode_returns=True)
                    VLM_agent.reset_data()
                    step_ft = 0
                    target_agent.save(model_dir, step)
                    L.log('train/get_ft_count', VLM_agent.get_ft_count(), step)
                else:
                    replay_buffer.reset_ft_data(align_episode_returns=True)
                    VLM_agent.reset_data()
                    step_ft = 0
            step_ft += 1

        obs = next_obs
        info = next_info
        episode_step += 1
        target_step = relative_step + 1
        if not evaluate_vlm_ft_checkpoints and target_step in periodic_eval_step_set:
            target_agent.save(model_dir, f"target_{target_step}")
            print(f"========== Saved target checkpoint at {target_step} steps ==========")

    print(
        f"========== Target training loop completed: task={args.target_task}, "
        f"steps={args.target_steps} =========="
    )
    target_agent.save_latest(model_dir, task_name)
    if evaluate_vlm_ft_checkpoints:
        for checkpoint_step in args.vlm_ft_eval_steps:
            actor_path = os.path.join(model_dir, f"actor_{checkpoint_step}.pt")
            critic_path = os.path.join(model_dir, f"critic_{checkpoint_step}.pt")
            missing = [path for path in (actor_path, critic_path) if not os.path.isfile(path)]
            if missing:
                raise FileNotFoundError(
                    "Requested VLM-FT evaluation checkpoint is incomplete: "
                    + ", ".join(missing)
                )
            target_agent.load(model_dir, checkpoint_step)
            evaluate(env, args, target_agent, video, args.num_eval_episodes, L,
                     do_carla_metrics=True, res_dir=res_dir,
                     env_name2id=carla_env_name2id, scenario_name=task_name,
                     checkpoint_step=checkpoint_step)
    if args.evaluate_periodic_checkpoints:
        for checkpoint_step in periodic_eval_steps:
            target_agent.load(model_dir, f"target_{checkpoint_step}")
            evaluate(env, args, target_agent, video, args.num_eval_episodes, L,
                     do_carla_metrics=True, res_dir=res_dir,
                     env_name2id=carla_env_name2id, scenario_name=task_name,
                     checkpoint_step=checkpoint_step)
        # Loading a periodic checkpoint changes the in-memory policy. Restore
        # the final training weights before the existing final evaluation.
        target_agent.load_latest(model_dir, task_name)
    print("========== Evaluating final target model ==========")
    evaluate(env, args, target_agent, video, args.num_eval_episodes, L,
             do_carla_metrics=True, res_dir=res_dir,
             env_name2id=carla_env_name2id, scenario_name=task_name,
             checkpoint_step="final")
    if args.save_model:
        print("========== Evaluating best target model ==========")
        target_agent.load_best(model_dir, task_name)
        evaluate(env, args, target_agent, video, args.num_eval_episodes, L, do_carla_metrics=True,
                 res_dir=res_dir, env_name2id=carla_env_name2id, scenario_name=task_name,
                 checkpoint_step="best")
    else:
        print("========== Best-model evaluation skipped: --save_model is disabled ==========")
    print(
        f"========== Run fully completed: task={args.target_task}, "
        f"target_steps={args.target_steps}, final_eval_episodes={args.num_eval_episodes} =========="
    )
    finish_carla_env(env)
    sys.stdout = original_stdout
    sys.stderr = original_stderr
    terminal_log.close()


if __name__ == '__main__':
    main()
