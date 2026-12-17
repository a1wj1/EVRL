import csv
import json
import os
import time
import warnings
import argparse

import gym
import numpy as np
import torch

import atari_env.freeway as atari
import atari_env.wrappers as wrappers
import utils_mt as utils
from agent.my_agent_atari import DeepmdpAgent
from agent.vlm_agent_atari_SFT import VLM_Agent
from env_ids import atari_freeway_env_name2id
from logger import Logger
from video import VideoRecorder

warnings.filterwarnings('ignore')
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--algorithm', default='mtsac', type=str)

    parser.add_argument('--domain_name', default='atari_freeway', choices=['atari_freeway'])
    parser.add_argument('--task_name', default='0')
    parser.add_argument('--pre_transform_image_size', default=100, type=int)
    parser.add_argument('--image_size', default=128, type=int)
    parser.add_argument('--action_repeat', default=1, type=int)
    parser.add_argument('--frame_stack', default=3, type=int)
    parser.add_argument('--total_frames', default=1000, type=int)
    parser.add_argument('--loss_type', default='value', type=str,
                        choices=['value', 'loss', 'similarity', 'anneal', 'expert'])
    parser.add_argument('--critic_replay_mode', default='target_only',
                        choices=['mixed', 'target_only', 'target_replace'],
                        help='Critic replay: mixed actor batch, a separately sampled target-only batch, or replace only source rows with target transitions.')

    parser.add_argument('--replay_buffer_capacity', default=100000, type=int)
    parser.add_argument('--init_steps', default=1000, type=int)
    parser.add_argument('--num_train_steps', default=1000000, type=int)
    parser.add_argument('--batch_size', default=512, type=int)
    parser.add_argument('--hidden_dim', default=256, type=int)
    parser.add_argument('--k', default=3, type=int)
    parser.add_argument('--bisim_coef', default=0.5, type=float)
    parser.add_argument('--load_encoder', default=None, type=str)
    parser.add_argument('--vlm_freq', default=10, type=int)
    # Legacy optional critic initialization.  DeepmdpAgent does not expose the
    # old load_critic() API, so keep it disabled unless that path is explicitly
    # implemented and requested by a caller.
    parser.add_argument('--load_critic_best', default=0, type=int)
    parser.add_argument('--critic_best_path', default=None, type=str)

    parser.add_argument('--eval_freq', default=10, type=int)
    parser.add_argument('--num_eval_episodes', default=10, type=int)
    parser.add_argument('--periodic_eval_steps', default=[10000, 25000, 50000, 75000, 100000],
                        nargs='*', type=int,
                        help='Target-task steps at which to save checkpoints for post-training evaluation.')
    parser.add_argument('--distracting_cs_intensity', default=0., type=float)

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
    parser.add_argument('--encoder_tau', default=0.05, type=float)
    parser.add_argument('--encoder_stride', default=1, type=int)
    parser.add_argument('--decoder_type', default='pixel', type=str, choices=['pixel', 'identity'])
    parser.add_argument('--decoder_lr', default=1e-3, type=float)
    parser.add_argument('--decoder_update_freq', default=1, type=int)
    parser.add_argument('--decoder_weight_lambda', default=0.0, type=float)
    parser.add_argument('--num_layers', default=4, type=int)
    parser.add_argument('--num_filters', default=32, type=int)
    parser.add_argument('--num_shared_layers', default=11, type=int)
    parser.add_argument('--num_head_layers', default=0, type=int)
    parser.add_argument('--projection_dim', default=100, type=int)
    parser.add_argument('--aux_lr', default=1e-3, type=float)
    parser.add_argument('--aux_beta', default=0.9, type=float)
    parser.add_argument('--aux_update_freq', default=2, type=int)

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
    parser.add_argument('--target_steps_per_switch', default=100000, type=int)
    parser.add_argument('--use_mtsac', default=False, action='store_true')
    parser.add_argument('--use_mhsac', default=False, action='store_true')

    parser.add_argument('--data_augs', default='rand_conv', type=str)
    parser.add_argument('--augment', default='conv', type=str, choices=['none', 'conv', 'overlay', 'splice'])
    parser.add_argument('--log_interval', default=100, type=int)
    parser.add_argument('--data_len', default=5000, type=int)
    parser.add_argument('--quantile', default=95, type=int)
    parser.add_argument('--z_score_value', default=5000, type=float)
    parser.add_argument('--project_name', default="None", type=str)

    parser.add_argument('--source_tasks', default=['0', '1', '2', '3'], nargs='+')
    parser.add_argument('--target_task', default='4', type=str)
    parser.add_argument('--source_weights', default=[0.25, 0.25, 0.25, 0.25], nargs='+', type=float)
    parser.add_argument('--source_steps', default=500000, type=int)
    parser.add_argument('--source_steps_per_task', default=None, type=int)
    parser.add_argument('--source_vlm_start_steps', default=50000, type=int)
    parser.add_argument('--source_policy_dirs', default=[], nargs='*', type=str,
                        help='Pretrained source-policy directories, one per source task. '
                             'When provided, source policies are frozen and used only for rollout collection.')
    parser.add_argument('--source_rebuild_only', action='store_true',
                        help='Rebuild source VLM/memory and exit before target training.')
    parser.add_argument('--policy_mean_source_tasks', default=[], nargs='+', type=str,
                        help='Source task checkpoint suffixes used for policy-mean target initialization.')
    parser.add_argument('--policy_mean_source_dirs', default=[], nargs='+', type=str,
                        help='One checkpoint directory per task in --policy_mean_source_tasks.')
    parser.add_argument('--policy_reuse_source_task', default=None, type=str,
                        help='Load exactly one source best policy without parameter averaging.')
    parser.add_argument('--policy_reuse_source_dir', default=None, type=str,
                        help='Checkpoint directory for --policy_reuse_source_task.')
    parser.add_argument('--target_steps', default=None, type=int)
    parser.add_argument('--final_eval_only', action='store_true',
                        help='Run one best-checkpoint evaluation only after target training.')
    parser.add_argument('--eval_only', action='store_true',
                        help='Evaluate the initialized policy directly without target training.')
    parser.add_argument('--target_vlm_mix_start_ratio', default=0.0, type=float)
    parser.add_argument('--target_vlm_mix_end_ratio', default=0.0, type=float)
    parser.add_argument('--target_vlm_mix_decay_steps', default=30000, type=int)
    parser.add_argument('--retrieval_similarity_threshold', default=0.93, type=float,
                        help='Minimum visual/task similarity used when retrieving source memories.')
    parser.add_argument('--memory_merge_similarity_threshold', default=0.96, type=float,
                        help='Similarity threshold used to merge/deduplicate memories when writing.')
    parser.add_argument('--target_clear_source_memory_step', default=-1, type=int,
                        help='Clear restored source task memories after this many target steps; set <0 to disable.')
    parser.add_argument('--memory_ablation', default='both', type=str,
                        choices=['both', 'source_only', 'target_only'],
                        help='Memory source used during target training.')
    parser.add_argument('--source_progress_log_interval', default=1000, type=int)
    parser.add_argument('--source_schedule', default='random', type=str,
                        choices=['random', 'round_robin', 'sequential'])
    parser.add_argument('--target_init_from_source', default=False, action='store_true')
    parser.add_argument('--target_init_checkpoint', default='best', type=str,
                        choices=['best', 'latest'])
    parser.add_argument('--resume', default=False, action='store_true')
    parser.add_argument('--resume_vlm_path', default='', type=str)
    parser.add_argument('--resume_memory_path', default='', type=str)
    parser.add_argument('--resume_model_path', default='', type=str)
    parser.add_argument('--vlm_intervention', default=True, action='store_true')
    parser.add_argument('--disable_vlm_intervention', default=False, action='store_true')
    parser.add_argument('--vlm_intervention_warmup', default=0, type=int)
    parser.add_argument('--vlm_intervention_start_prob', default=0.5, type=float)
    parser.add_argument('--vlm_intervention_end_prob', default=0.0, type=float)
    parser.add_argument('--vlm_intervention_decay_steps', default=1000, type=int)

    args = parser.parse_args()
    if not 0 <= args.quantile < 100:
        parser.error('--quantile must be in [0, 100)')
    if not 0.0 <= args.retrieval_similarity_threshold <= 1.0:
        parser.error('--retrieval_similarity_threshold must be in [0, 1]')
    if not 0.0 <= args.memory_merge_similarity_threshold <= 1.0:
        parser.error('--memory_merge_similarity_threshold must be in [0, 1]')
    args.vlm_intervention = args.vlm_intervention and not args.disable_vlm_intervention

    intensities = {0., 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5}
    assert args.distracting_cs_intensity in intensities
    assert args.algorithm in {'radsac', 'raddeepmdp', 'deepmdp', 'mtsac', 'drq', 'madi', 'curl', 'sac', 'mhsac'}

    if args.algorithm in {'mtsac', 'mhsac', 'deepmdp', 'sac'}:
        args.image_size = 84
        args.image_crop_size = 84
    elif args.algorithm in {'raddeepmdp'}:
        args.image_size = 108
        args.image_crop_size = 108
        args.pre_transform_image_size = 100
    else:
        args.image_size = 100
        args.image_crop_size = 84

    if args.algorithm in {'mhsac'}:
        args.use_mtsac = False
        args.use_mhsac = True
    else:
        args.use_mtsac = False
        args.use_mhsac = False

    return args


def make_atari_env(task_name, run_name, args):
    env = atari.Atari_Freeway(
        task_name,
        run_name,
        args.frame_stack,
        args.action_repeat,
        (args.image_size, args.image_size),
        gray=False,
        noops=30,
        lives="unused",
        sticky=False,
        actions="needed",
        resize="opencv",
        seed=args.seed,
        switch_interval=args.target_steps_per_switch,
        switch_mode="sequential"
    )
    env = wrappers.OneHotAction(env)
    env = wrappers.TimeLimit(env, 108000)
    return env


def evaluate(env, args, agent, video, num_episodes, L, step, env_name2id=None, res_dir="", task_name=""):
    all_ep_rewards = []
    video_step = 0
    filepath = os.path.join(res_dir, f"{task_name}_{args.seed}_eval_step{step}.csv")
    episode_txt_path = os.path.join(res_dir, f"{task_name}_{args.seed}_eval_step{step}.txt")

    for i in range(num_episodes):
        timestep = env.reset()
        obs = timestep['image']
        video.init(enabled=True)
        done = False
        episode_reward = 0
        while not done:
            if args.algorithm == 'raddeepmdp':
                if isinstance(obs, utils.LazyFrames):
                    obs = np.array(obs)
                if args.encoder_type == 'pixel' and 'crop' in args.data_augs:
                    obs = utils.center_crop_image(obs, args.image_size)
                if args.encoder_type == 'pixel' and 'translate' in args.data_augs:
                    obs = utils.center_crop_image(obs, args.pre_transform_image_size)
                    obs = utils.center_translate(obs, args.image_size)

            with utils.eval_mode(agent):
                action = agent.select_action(obs)
            timestep, reward, done, next_info = env.step(action)
            obs = timestep['image']

            video.record_atari(env)
            episode_reward += reward
            video_step += 1

        append_to_csv(i, episode_reward, filepath)
        append_episode_result(episode_txt_path, episode_reward)

        all_ep_rewards.append(episode_reward)
        video.save(f'{task_name}_step{step}_{i}.mp4')
        video_step = 0

    mean_ep_reward = np.mean(all_ep_rewards)
    best_ep_reward = np.max(all_ep_rewards)
    std_ep_reward = np.std(all_ep_rewards)
    to_write = (f"Task {task_name} @ {step} target steps - Mean: {mean_ep_reward:.2f}, "
                f"Std: {std_ep_reward:.2f}, Best: {best_ep_reward:.2f}\n")
    print(to_write)
    with open(os.path.join(res_dir, "res.txt"), "a") as f:
        f.write(to_write)
    summary_path = os.path.join(res_dir, f"{task_name}_{args.seed}_eval_summary.csv")
    if not os.path.exists(summary_path):
        with open(summary_path, "w", newline="") as f:
            csv.writer(f).writerow(["target_step", "mean", "std", "best", "episodes"])
    with open(summary_path, "a", newline="") as f:
        csv.writer(f).writerow([step, mean_ep_reward, std_ep_reward, best_ep_reward, num_episodes])


def make_deepmdp_agent(obs_shape, action_shape, args, device):
    agent = DeepmdpAgent(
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
        data_augs=args.data_augs
    )
    if args.load_encoder:
        encoder_dict = torch.load(args.load_encoder)
        encoder_dict = {k[8:]: v for k, v in encoder_dict.items() if 'encoder.' in k}
        agent.actor.encoder.load_state_dict(encoder_dict)
        agent.critic.encoder.load_state_dict(encoder_dict)

    if args.load_critic_best == 1:
        raise ValueError(
            '--load_critic_best=1 is not supported by DeepmdpAgent. '
            'Use the policy checkpoint options such as --policy_mean_source_dirs '
            'or --policy_reuse_source_dir instead.'
        )
    print("--------------------loss_type:", args.loss_type)
    return agent


def append_episode_result(filename, episode_reward):
    """Match Walker/Atari result data: one episode return per line, no header."""
    with open(filename, 'a', encoding='utf-8') as file:
        file.write(f"{episode_reward}\n")


def append_to_csv(step, episode_reward, filename='episode_rewards.csv'):
    if not os.path.exists(filename):
        with open(filename, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['Step', 'Value'])

    with open(filename, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([step, episode_reward])


def build_source_step_quotas(source_tasks, source_weights, total_steps):
    normalized = np.array(source_weights, dtype=float)
    normalized = normalized / normalized.sum()

    quotas = {}
    assigned = 0
    for idx, task in enumerate(source_tasks):
        if idx == len(source_tasks) - 1:
            quotas[task] = total_steps - assigned
        else:
            quota = int(total_steps * normalized[idx])
            quotas[task] = quota
            assigned += quota
    return quotas


def resolve_training_steps(args):
    if args.source_steps_per_task is not None:
        args.source_steps = args.source_steps_per_task * len(args.source_tasks)
    else:
        args.source_steps_per_task = args.source_steps // len(args.source_tasks)

    if args.target_steps is None:
        args.target_steps = max(0, args.num_train_steps - args.source_steps)

    args.total_train_steps = args.source_steps + args.target_steps
    return args


def get_active_source_tasks(source_tasks, source_task_steps, source_step_quotas):
    return [task for task in source_tasks if source_task_steps[task] < source_step_quotas[task]]


def reset_source_ft_progress(source_ft_progress, active_tasks):
    for task in active_tasks:
        source_ft_progress[task] = 0


def format_source_progress(source_tasks, source_task_steps, source_step_quotas,
                           source_ft_progress, source_vlm_start_steps):
    parts = []
    for task in source_tasks:
        step = source_task_steps[task]
        quota = source_step_quotas[task]
        pct = 100.0 * step / max(1, quota)
        if step >= source_vlm_start_steps:
            vlm_status = "vlm:on"
        else:
            vlm_status = f"vlm_in:{source_vlm_start_steps - step}"
        parts.append(
            f"{task}={step}/{quota} ({pct:.1f}%, {vlm_status}, "
            f"ft_progress={source_ft_progress[task]})"
        )
    return " | ".join(parts)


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


def load_source_rollout_policies(source_agents, source_tasks, source_policy_dirs):
    if not source_policy_dirs:
        return {task: False for task in source_tasks}
    if len(source_policy_dirs) != len(source_tasks):
        raise ValueError(
            f'--source_policy_dirs requires one path per source task: '
            f'{len(source_policy_dirs)} paths for {len(source_tasks)} tasks'
        )

    loaded = {}
    for task, policy_dir in zip(source_tasks, source_policy_dirs):
        if not os.path.isdir(policy_dir):
            raise FileNotFoundError(f'Source policy dir does not exist for {task}: {policy_dir}')
        source_agents[task].load_best(policy_dir, task)
        loaded[task] = True
        print(f'========== Loaded frozen source rollout policy: {task} from {policy_dir} ==========')
    return loaded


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


def choose_vlm_intervention_action(
        rl_action, vlm_action, args, phase_step,
        allow_vlm_candidate, L=None, log_step=None, log_prefix='train/vlm_intervention'
):
    rl_action = np.array(rl_action)
    vlm_action = np.array(vlm_action)
    stats = {
        'prob': vlm_intervention_prob(args, phase_step),
        'executed': 0.0,
        'candidate': float(allow_vlm_candidate),
    }

    should_try = (
        allow_vlm_candidate
        and stats['prob'] > 0.0
        and np.random.rand() < stats['prob']
    )

    if should_try:
        stats['executed'] = 1.0
        action = vlm_action
        source = 'vlm'
    else:
        action = rl_action
        source = 'rl'

    if L is not None and log_step is not None:
        for key, value in stats.items():
            L.log(f'{log_prefix}/{key}', value, log_step)

    return action, source, stats


def main():
    args = parse_args()
    source_steps_per_task_explicit = args.source_steps_per_task is not None
    args.replay_buffer_capacity = 100000
    utils.set_seed_everywhere(args.seed)
    gym.logger.set_level(40)

    args = resolve_training_steps(args)
    if args.resume:
        # Source artifacts are restored rather than trained in this run, so the
        # run-local total and target step axis both describe target work only.
        args.total_train_steps = args.target_steps
    args.source_vlm_start_steps = getattr(args, 'source_vlm_start_steps', 50000)

    args.task_name = ["0", "1", "2", "3", "4", "5", "6", "7"]
    num_tasks = len(args.task_name)
    env_name2id = atari_freeway_env_name2id

    work_dir = args.work_dir + '_' + "seed_{}_".format(args.seed) + time.strftime("%Y_%m_%d_%H_%M_%S")
    try:
        os.makedirs(work_dir, exist_ok=True)
    except OSError as exc:
        raise OSError(
            f"Failed to create Atari run directory '{os.path.abspath(work_dir)}': {exc}"
        ) from exc
    if not os.path.isdir(work_dir):
        raise RuntimeError(f"Atari run directory was not created: {os.path.abspath(work_dir)}")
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
    with open(os.path.join(work_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, sort_keys=True, indent=4)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.loss_type != "value" and args.loss_type != "expert":
        resume_vlm_path = utils.find_latest_merged_model_path(args.resume_vlm_path or buffer_dir) if args.resume else None
        if args.resume:
            print(f"========== Resume VLM path resolved: {resume_vlm_path} ==========")
        VLM_agent = VLM_Agent(args.domain_name, device, res_dir, args.data_len, buffer_dir, args.seed,
                              args.project_name, args.algorithm, "Qwen",
                              ft=bool(resume_vlm_path), weight_path=resume_vlm_path or "")
        should_use_rehearsal = True
        should_vlm_buffer = True
    else:
        VLM_agent = None
        should_use_rehearsal = False
        should_vlm_buffer = False

    L = Logger(work_dir, use_tb=args.save_tb)

    run_name = f"Freeway_{args.seed}"
    source_envs = {task: make_atari_env(task, run_name, args) for task in args.source_tasks}
    target_env = make_atari_env(args.target_task, run_name, args)
    env = target_env
    VLM_init = np.array(env.action_space.sample())

    print("env.action_space:", env.action_space)
    assert torch.cuda.is_available(), 'must have cuda enabled'

    cropped_obs_shape = (1 * args.frame_stack, args.image_crop_size, args.image_crop_size)
    print('Observations:', env.observation_space.shape)
    print('Cropped observations:', cropped_obs_shape)

    if args.algorithm in {"sac", "drq", "madi", "curl"}:
        replay_buffer = utils.ReplayBuffer(
            obs_shape=env.observation_space.shape,
            action_shape=env.action_space.shape,
            capacity=args.replay_buffer_capacity,
            batch_size=args.batch_size,
            device=device,
            image_size=args.image_crop_size
        )
        source_buffers = {
            task: utils.ReplayBuffer(
                obs_shape=env.observation_space.shape,
                action_shape=env.action_space.shape,
                capacity=args.replay_buffer_capacity,
                batch_size=args.batch_size,
                device=device,
                image_size=args.image_crop_size
            ) for task in args.source_tasks
        }
    else:
        replay_buffer = utils.MultiTaskReplayBuffer(
            obs_shape=env.observation_space.shape,
            action_shape=env.action_space.shape,
            capacity=args.replay_buffer_capacity,
            batch_size=args.batch_size,
            device=device,
            num_tasks=num_tasks,
            env_name=args.domain_name,
            Loss_type=args.loss_type,
            should_use_rehearsal=should_use_rehearsal,
            should_vlm_buffer=should_vlm_buffer,
            retrieval_similarity_threshold=args.retrieval_similarity_threshold,
            memory_merge_similarity_threshold=args.memory_merge_similarity_threshold
        )
        source_buffers = {}
        per_task_capacity = args.replay_buffer_capacity
        for task in args.source_tasks:
            source_buffers[task] = utils.MultiTaskReplayBuffer(
                obs_shape=env.observation_space.shape,
                action_shape=env.action_space.shape,
                capacity=per_task_capacity,
                batch_size=args.batch_size,
                device=device,
                num_tasks=1,
                env_name=args.domain_name,
                Loss_type=args.loss_type,
                should_use_rehearsal=should_use_rehearsal,
                should_vlm_buffer=False,
                retrieval_similarity_threshold=args.retrieval_similarity_threshold,
                memory_merge_similarity_threshold=args.memory_merge_similarity_threshold
            )
    if args.resume and VLM_agent is not None:
        restored_memory = utils.load_memory_snapshot_if_available(
            replay_buffer, args.resume_memory_path or source_memory_dir
        )
        if restored_memory:
            print(f"========== Restored memory: {restored_memory} ==========")

    if should_vlm_buffer:
        for task_name in list(args.source_tasks) + [args.target_task]:
            task_id = replay_buffer.vlm_buffer.env_name2id[task_name]
            if task_id not in replay_buffer.vlm_buffer.task_buffers:
                replay_buffer.vlm_buffer.add_task(task_name)

    source_agents = {
        task: make_deepmdp_agent(
            obs_shape=env.observation_space.shape,
            action_shape=env.action_space.shape,
            args=args,
            device=device
        ) for task in args.source_tasks
    }
    source_policy_loaded = load_source_rollout_policies(
        source_agents, args.source_tasks, args.source_policy_dirs
    )
    target_agent = make_deepmdp_agent(
        obs_shape=env.observation_space.shape,
        action_shape=env.action_space.shape,
        args=args,
        device=device
    )

    if args.policy_mean_source_tasks or args.policy_mean_source_dirs:
        if len(args.policy_mean_source_tasks) != len(args.policy_mean_source_dirs):
            raise ValueError(
                '--policy_mean_source_tasks and --policy_mean_source_dirs must have equal lengths'
            )
        if args.target_task in args.policy_mean_source_tasks:
            raise ValueError('policy mean source tasks must not include the target task')
        target_agent.load_policy_mean(
            args.policy_mean_source_dirs,
            args.policy_mean_source_tasks,
            checkpoint='best',
        )
    if args.policy_reuse_source_task or args.policy_reuse_source_dir:
        if not args.policy_reuse_source_task or not args.policy_reuse_source_dir:
            raise ValueError(
                '--policy_reuse_source_task and --policy_reuse_source_dir must be provided together'
            )
        if args.policy_mean_source_tasks or args.policy_mean_source_dirs:
            raise ValueError('policy mean and policy reuse initialization are mutually exclusive')
        if args.policy_reuse_source_task == args.target_task:
            raise ValueError('policy reuse source task must differ from the target task')
        source_dir = args.policy_reuse_source_dir
        nested_model_dir = os.path.join(source_dir, 'model')
        if os.path.isdir(nested_model_dir):
            source_dir = nested_model_dir
        target_agent.load_best(source_dir, args.policy_reuse_source_task)
        print(
            f'========== Single-policy reuse initialization: '
            f'source={args.policy_reuse_source_task}, model_dir={source_dir} =========='
        )

    if args.eval_only:
        print(
            f'========== Direct transfer evaluation: target={args.target_task}, '
            f'episodes={args.num_eval_episodes} =========='
        )
        evaluate(
            target_env, args, target_agent, video, args.num_eval_episodes, L, 'direct',
            env_name2id=env_name2id, res_dir=res_dir, task_name=args.target_task
        )
        for source_env in source_envs.values():
            if hasattr(source_env, 'close'):
                source_env.close()
        if hasattr(target_env, 'close'):
            target_env.close()
        return

    print(f"========== Source Parallel Training: {args.source_tasks} "
          f"with weights {args.source_weights} for {args.source_steps} total steps "
          f"({args.source_steps_per_task} steps/task target) "
          f"(schedule={args.source_schedule}) ==========")

    source_weights = np.array(args.source_weights, dtype=float)
    source_weights = source_weights / source_weights.sum()
    if source_steps_per_task_explicit:
        source_step_quotas = {
            task: args.source_steps_per_task for task in args.source_tasks
        }
    else:
        source_step_quotas = build_source_step_quotas(
            args.source_tasks, args.source_weights, args.source_steps
        )
    source_task_steps = {task: 0 for task in args.source_tasks}
    source_last_vlm_action = {task: VLM_init.copy() for task in args.source_tasks}
    source_last_vis_feat = {task: torch.rand(2048).to(device) for task in args.source_tasks}
    source_last_task_feat = {task: torch.rand(2048).to(device) for task in args.source_tasks}
    source_global_step = args.source_steps if args.resume else 0
    source_episode_count_total = 0
    source_ft_progress = {task: 0 for task in args.source_tasks}
    sequential_task_idx = 0
    total_rehearsal_steps = 0
    warnming_up = 1
    first_time = False
    source_log_start_time = time.time()
    next_source_progress_log_step = 0
    source_progress_log_interval = max(1, args.source_progress_log_interval)

    if args.resume:
        print("========== Resume Mode: skip source training and restore artifacts for target ==========")

    while source_global_step < args.source_steps:
        if args.source_schedule == 'random':
            task_name = np.random.choice(args.source_tasks, p=source_weights)
        elif args.source_schedule == 'round_robin':
            task_name = args.source_tasks[source_episode_count_total % len(args.source_tasks)]
        else:
            while sequential_task_idx < len(args.source_tasks) - 1 and \
                    source_task_steps[args.source_tasks[sequential_task_idx]] >= \
                    source_step_quotas[args.source_tasks[sequential_task_idx]]:
                sequential_task_idx += 1
            task_name = args.source_tasks[sequential_task_idx]

        if source_task_steps[task_name] >= source_step_quotas[task_name]:
            if all(source_task_steps[t] >= source_step_quotas[t] for t in args.source_tasks):
                break
            continue

        env = source_envs[task_name]
        agent = source_agents[task_name]
        source_buffer = source_buffers[task_name]
        source_episode_count_total += 1

        timestep = env.reset()
        obs = timestep['image']
        done = False
        episode_reward = 0
        episode_step = 0
        reward = 0
        use_action_loss = False
        source_last_vlm_action[task_name] = VLM_init.copy()
        source_last_vis_feat[task_name] = torch.rand(2048).to(device)
        source_last_task_feat[task_name] = torch.rand(2048).to(device)

        while not done and source_global_step < args.source_steps:
            task_step = source_task_steps[task_name]
            source_vlm_enabled = (
                args.loss_type != "value" and args.loss_type != "expert"
                and task_step >= args.source_vlm_start_steps
                and not source_policy_loaded[task_name]
            )

            if task_step < args.init_steps and not source_policy_loaded[task_name]:
                rl_action = np.array(env.action_space.sample())
                if source_vlm_enabled:
                    with torch.no_grad():
                        if episode_step % args.vlm_freq == 0:
                            post_action_image = env.render(mode='rgb_array', height=128, width=128)
                            vlm_action, vis_feat, task_feat = VLM_agent.select_action(
                                post_action_image, episode_step, args.seed, env.current_task_name
                            )
                            if first_time is False:
                                replay_buffer.set_last_vis_feat(vis_feat)
                                first_time = True
                            use_action_loss = True
                            source_last_vlm_action[task_name] = np.array(vlm_action)
                            source_last_vis_feat[task_name] = vis_feat
                            source_last_task_feat[task_name] = task_feat
            else:
                if source_vlm_enabled:
                    with torch.no_grad():
                        if episode_step != 0 and episode_step % args.vlm_freq == 0:
                            post_action_image = env.render(mode='rgb_array', height=128, width=128)
                            vlm_action, vis_feat, task_feat = VLM_agent.select_action(
                                post_action_image, episode_step, args.seed, env.current_task_name
                            )
                            use_action_loss = True
                            source_last_vlm_action[task_name] = np.array(vlm_action)
                            source_last_vis_feat[task_name] = vis_feat
                            source_last_task_feat[task_name] = task_feat

                with utils.eval_mode(agent):
                    if source_policy_loaded[task_name]:
                        rl_action = np.array(agent.select_action(obs))
                    else:
                        rl_action = np.array(agent.sample_action(obs))

            if source_policy_loaded[task_name]:
                source_last_vlm_action[task_name] = rl_action.copy()

            if (not source_policy_loaded[task_name] and
                    task_step >= args.init_steps and len(source_buffer) > 0):
                num_updates = args.init_steps if task_step == args.init_steps else 1
                for _ in range(num_updates):
                    if args.loss_type != "value" and args.loss_type != "expert":
                        agent.update(env_name2id[task_name], args.algorithm, source_buffer, L, task_step,
                                     Loss_type=args.loss_type, total_rehearsal_steps=total_rehearsal_steps,
                                     ft_count=VLM_agent.get_ft_count(), warnming_up=warnming_up,
                                     disable_rehearsal=True, disable_vlm_guidance=True)
                    else:
                        agent.update(env_name2id[task_name], args.algorithm, source_buffer, L, task_step,
                                     Loss_type=args.loss_type, total_rehearsal_steps=total_rehearsal_steps,
                                     ft_count=0, warnming_up=warnming_up)
            timestep, reward, done, next_info = env.step(rl_action)
            next_obs = timestep['image']
            done_bool = 0 if episode_step + 1 == 108000 else float(done)
            episode_reward += reward
            if done:
                append_episode_result(
                    os.path.join(res_dir, f"{task_name}_{args.seed}.txt"), episode_reward
                )
            select_rewards = reward
            post_action_image = env.render(mode='rgb_array', height=256, width=256)

            if args.algorithm in {"sac", "drq", "madi", "curl"}:
                source_buffer.add(obs, rl_action, source_last_vlm_action[task_name], select_rewards, reward,
                                  next_obs, done_bool, post_action_image)
                replay_buffer.add(obs, rl_action, source_last_vlm_action[task_name], select_rewards, reward,
                                  next_obs, done_bool, post_action_image)
            else:
                source_buffer.add(obs, rl_action, source_last_vlm_action[task_name], select_rewards, reward,
                                  next_obs, done_bool, post_action_image, task_name,
                                  source_last_vis_feat[task_name], source_last_task_feat[task_name],
                                  task_step, total_rehearsal_steps, use_action_loss)
                replay_buffer.add(obs, rl_action, source_last_vlm_action[task_name], select_rewards, reward,
                                  next_obs, done_bool, post_action_image, task_name,
                                  source_last_vis_feat[task_name], source_last_task_feat[task_name],
                                  source_global_step, total_rehearsal_steps, use_action_loss)
            use_action_loss = False
            if source_task_steps[task_name] >= args.source_vlm_start_steps:
                source_ft_progress[task_name] += 1
            if args.loss_type != "value":
                base_z_score = args.z_score_value * 2
                z_score_value = base_z_score + base_z_score * VLM_agent.get_ft_count()
                L.log('train/z_score_value', z_score_value, source_global_step)
                active_source_tasks = get_active_source_tasks(args.source_tasks, source_task_steps, source_step_quotas)
                ready_for_balanced_ft = (
                    source_global_step >= args.init_steps and
                    len(active_source_tasks) > 0 and
                    all(source_task_steps[task] >= args.source_vlm_start_steps for task in active_source_tasks) and
                    all(source_ft_progress[task] >= z_score_value for task in active_source_tasks)
                )
                if ready_for_balanced_ft:
                    # Filtering groups all accumulated source transitions by
                    # task. Keep the VLM batch balanced across every source
                    # task, including tasks that have just reached their quota.
                    current_task_ratio = 1.0 / len(args.source_tasks)
                    anchor_task = args.source_tasks[0]
                    res = replay_buffer.filter_experience(
                        VLM_agent, agent, L, source_global_step, args.seed,
                        quantile=args.quantile,
                        data_per_task=None,
                        current_task_ratio=current_task_ratio,
                        res_dir=buffer_dir, ft_count=VLM_agent.get_ft_count(), cur_task_name=anchor_task,
                        Loss_type=args.loss_type, warning_up=warnming_up,
                        mode="cached_proportional",
                        exact_quantile_count=True,
                    )
                    L.log('train/current_task_ratio', current_task_ratio, source_global_step)
                    if res is True:
                        VLM_agent.set_training_stage("source")
                        VLM_agent.create_json()
                        VLM_agent.train_model()
                        if args.loss_type == "similarity":
                            replay_buffer.train_memory(source_global_step, L, anchor_task, VLM_agent)
                            utils.save_memory_snapshot_if_available(replay_buffer, source_memory_dir, source_global_step, stage='source')
                        utils.save_vlm_buffer_snapshot_if_available(replay_buffer, buffer_dir, source_global_step, stage='source')
                        replay_buffer.reset_ft_data()
                        VLM_agent.reset_data()
                        reset_source_ft_progress(source_ft_progress, active_source_tasks)
                        L.log('train/get_ft_count', VLM_agent.get_ft_count(), source_global_step)
                    else:
                        replay_buffer.reset_ft_data()
                        VLM_agent.reset_data()
                        reset_source_ft_progress(source_ft_progress, active_source_tasks)
                        print(f"[Source FT skipped] step={source_global_step}, tasks={active_source_tasks}")

            obs = next_obs
            episode_step += 1
            source_global_step += 1
            source_task_steps[task_name] += 1
            if task_step < args.source_vlm_start_steps <= source_task_steps[task_name]:
                print(
                    f"========== Source VLM enabled: task={task_name}, "
                    f"task_step={source_task_steps[task_name]}, "
                    f"source_global_step={source_global_step} =========="
                )
            if source_global_step >= next_source_progress_log_step:
                print(
                    f"[Source Progress] global={source_global_step}/{args.source_steps} | "
                    f"{format_source_progress(args.source_tasks, source_task_steps, source_step_quotas, source_ft_progress, args.source_vlm_start_steps)}"
                )
                next_source_progress_log_step = source_global_step + source_progress_log_interval

            if source_task_steps[task_name] >= source_step_quotas[task_name]:
                done = True

        if hasattr(source_buffer, 'cal_return'):
            source_buffer.cal_return(args.discount)
        if hasattr(replay_buffer, 'cal_return'):
            replay_buffer.cal_return(args.discount)
        if args.save_model:
            agent.save_best(model_dir, episode_reward, task_name)
        filepath = os.path.join(res_dir, "{}_{}.csv".format(task_name, args.seed))
        append_to_csv(source_task_steps[task_name], episode_reward, filepath)
        L.log('train/duration', time.time() - source_log_start_time, source_global_step)
        L.log(f'train/{task_name}/episode_reward', episode_reward, source_global_step)
        L.log('train/episode_reward', episode_reward, source_global_step)
        L.log('train/task_name', env_name2id[task_name], source_global_step)
        L.log('train/episode', source_episode_count_total, source_global_step)
        L.dump(source_global_step)
        source_log_start_time = time.time()

    if not args.resume:
        for task in args.source_tasks:
            source_agents[task].save_latest(model_dir, task)
    else:
        print("========== Source Training Skipped in Resume Mode ==========")

    # print("========== Evaluating Source Tasks with Saved Models ==========")
    # for task in args.source_tasks:
    #     if args.save_model:
    #         source_agents[task].load_best(model_dir, task)
    #     else:
    #         source_agents[task].load_latest(model_dir, task)
    #     evaluate(source_envs[task], args, source_agents[task], video, args.num_eval_episodes, L,
    #              args.source_steps - 1, env_name2id=env_name2id, res_dir=res_dir, task_name=task)
    print("========== Source Evaluation Skipped ==========")

    if args.source_rebuild_only:
        memory_obj = getattr(replay_buffer, 'memory', None)
        memory_store = getattr(memory_obj, 'memory', {}) if memory_obj is not None else {}
        if not memory_store.get('task_names'):
            raise RuntimeError('Source rebuild completed but source memory is empty')
        print("========== Source Rebuild Only: Target Training Skipped ==========")
        for source_env in source_envs.values():
            try:
                source_env.close()
            except Exception as exc:
                print(f"Warning: failed to close source env cleanly: {exc}")
        try:
            target_env.close()
        except Exception as exc:
            print(f"Warning: failed to close target env cleanly: {exc}")
        return

    print(f"========== Target Training: {args.target_task} ==========")
    task_name = args.target_task
    env = target_env

    resume_source_model_dir = utils.find_resume_model_dir(
        args.resume_model_path or args.resume_vlm_path or args.resume_memory_path
    ) if args.resume else None
    init_model_dir = resume_source_model_dir or model_dir

    if (args.target_init_from_source or (args.resume and resume_source_model_dir)) \
            and not args.policy_mean_source_tasks:
        load_source_policy_for_target(
            target_agent, init_model_dir, args.source_tasks, args.target_init_checkpoint
        )

    if hasattr(replay_buffer, 'capacity'):
        replay_buffer.capacity = 100000
    if hasattr(replay_buffer, 'rehearsal_capacity'):
        replay_buffer.rehearsal_capacity = 100000
    if hasattr(replay_buffer, 'clear'):
        replay_buffer.clear()
    if args.loss_type != "value" and args.loss_type != "expert":
        memory_restore_hint = (
            args.resume_memory_path or source_memory_dir
        )
        if args.memory_ablation == 'target_only':
            restored_memory = None
            print("========== Memory ablation: target_only, skip source memory restore ==========")
        else:
            restored_memory = utils.load_memory_snapshot_if_available(
                replay_buffer, memory_restore_hint
            )
        if restored_memory:
            print(f"========== Restored target memory: {restored_memory} ==========")
        restored_vlm = utils.load_vlm_buffer_snapshot_if_available(
            replay_buffer, args.resume_vlm_path or buffer_dir
        )
        if restored_vlm:
            print(f"========== Restored target VLM buffer: {restored_vlm} ==========")
        VLM_agent.reset_ft_count()
        VLM_agent.set_training_stage("target")

    episode, episode_reward, done = 0, 0, True
    step_ft = 0
    start_time = time.time()
    total_rehearsal_steps = 0
    warnming_up = 5
    first_time = False
    use_action_loss = False
    source_memory_cleared = args.memory_ablation == 'target_only'
    target_vlm_candidates = 0
    target_vlm_executions = 0
    periodic_eval_steps = sorted({
        int(value) for value in args.periodic_eval_steps
        if 0 < int(value) <= args.target_steps
    })
    periodic_eval_step_set = set(periodic_eval_steps)

    # A resumed run starts a fresh target-only experiment, so its public step
    # axis (terminal logs, TensorBoard, CSV files, and checkpoints) starts at
    # zero instead of inheriting the configured source-step budget. Fresh runs
    # that actually train source tasks keep the original continuous axis.
    target_step_offset = 0 if args.resume else args.source_steps
    target_end_step = target_step_offset + args.target_steps
    print(
        f"========== Target step range: {target_step_offset}..{target_end_step - 1} "
        f"(resume={args.resume}) =========="
    )
    for step in range(target_step_offset, target_end_step):
        relative_step = step - target_step_offset
        if done:
            if relative_step > 0:
                L.log('train/duration', time.time() - start_time, step)
                start_time = time.time()
                L.dump(step)
                if hasattr(replay_buffer, 'cal_return'):
                    replay_buffer.cal_return(args.discount)

            if args.save_model:
                target_agent.save_best(model_dir, episode_reward, task_name)

            L.log('train/{}/episode_reward'.format(task_name), episode_reward, step)
            L.log('train/episode_reward', episode_reward, step)
            L.log('train/task_name', env_name2id[task_name], step)

            filepath = os.path.join(res_dir, "{}_{}.csv".format(task_name, args.seed))
            append_to_csv(step, episode_reward, filepath)

            timestep = env.reset()
            obs = timestep['image']
            done = False
            VLM_action = VLM_init
            episode_reward = 0
            episode_step = 0
            episode += 1
            reward = 0
            vis_feat = torch.rand(2048).to(device)
            task_feat = torch.rand(2048).to(device)
            L.log('train/episode', episode, step)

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

        if relative_step < args.init_steps:
            RL_action = np.array(env.action_space.sample())
            allow_vlm_candidate = False
            if args.loss_type != "value" and args.loss_type != "expert":
                with torch.no_grad():
                    if episode_step % args.vlm_freq == 0:
                        post_action_image = env.render(mode='rgb_array', height=128, width=128)
                        VLM_action, vis_feat, task_feat = VLM_agent.select_action(
                            post_action_image, episode_step, args.seed, env.current_task_name
                        )
                        if first_time is False:
                            replay_buffer.set_last_vis_feat(vis_feat)
                            first_time = True
                        use_action_loss = True
                        VLM_action = np.array(VLM_action)
                        allow_vlm_candidate = True
        else:
            allow_vlm_candidate = False
            if args.loss_type != "value" and args.loss_type != "expert":
                with torch.no_grad():
                    if episode_step != 0 and episode_step % args.vlm_freq == 0:
                        post_action_image = env.render(mode='rgb_array', height=128, width=128)
                        VLM_action, vis_feat, task_feat = VLM_agent.select_action(
                            post_action_image, episode_step, args.seed, env.current_task_name
                        )
                        use_action_loss = True
                        VLM_action = np.array(VLM_action)
                        allow_vlm_candidate = True

            with utils.eval_mode(target_agent):
                RL_action = np.array(target_agent.sample_action(obs))

        RL_action, action_source, vlm_stats = choose_vlm_intervention_action(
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
                    target_agent.update(env_name2id[task_name], args.algorithm, replay_buffer, L, step,
                                        Loss_type=args.loss_type, total_rehearsal_steps=total_rehearsal_steps,
                                        ft_count=VLM_agent.get_ft_count(), warnming_up=warnming_up,
                                        rehearsal_step=relative_step,
                                        critic_replay_mode=args.critic_replay_mode)
                else:
                    target_agent.update(env_name2id[task_name], args.algorithm, replay_buffer, L, step,
                                        Loss_type=args.loss_type, total_rehearsal_steps=total_rehearsal_steps,
                                        ft_count=0, warnming_up=warnming_up,
                                        rehearsal_step=relative_step,
                                        critic_replay_mode=args.critic_replay_mode)
        timestep, reward, done, next_info = env.step(RL_action)
        next_obs = timestep['image']
        done_bool = 0 if episode_step + 1 == 108000 else float(done)
        episode_reward += reward
        if done:
            append_episode_result(
                os.path.join(res_dir, f"{task_name}_{args.seed}.txt"), episode_reward
            )
        select_rewards = reward
        post_action_image = env.render(mode='rgb_array', height=256, width=256)

        if args.algorithm in {"sac", "drq", "madi", "curl"}:
            replay_buffer.add(obs, RL_action, VLM_action, select_rewards, reward, next_obs, done_bool, post_action_image)
        else:
            replay_buffer.add(obs, RL_action, VLM_action, select_rewards, reward,
                              next_obs, done_bool, post_action_image, task_name,
                              vis_feat, task_feat, step, total_rehearsal_steps, use_action_loss)
        use_action_loss = False
        if args.loss_type != "value":
            z_score_value = args.z_score_value + args.z_score_value * VLM_agent.get_ft_count()
            L.log('train/z_score_value', z_score_value, step)

            if relative_step >= args.init_steps and step_ft % z_score_value == 0:
                mix_progress = min(1.0, max(0.0, relative_step / max(1, args.target_vlm_mix_decay_steps)))
                source_vlm_mix_ratio = max(0.0, min(
                    1.0,
                    args.target_vlm_mix_start_ratio
                    + mix_progress * (
                        args.target_vlm_mix_end_ratio - args.target_vlm_mix_start_ratio
                    ),
                ))
                current_task_ratio = 1.0 - source_vlm_mix_ratio
                res = replay_buffer.filter_experience(
                    VLM_agent, target_agent, L, step, args.seed,
                    quantile=args.quantile,
                    data_per_task=args.data_len,
                    current_task_ratio=current_task_ratio,
                    res_dir=buffer_dir, ft_count=VLM_agent.get_ft_count(), cur_task_name=task_name,
                    Loss_type=args.loss_type, warning_up=warnming_up,
                    mode="cached_proportional",
                )
                L.log('train/current_task_ratio', current_task_ratio, step)
                if res is True:
                    VLM_agent.set_training_stage("target")
                    VLM_agent.create_json()
                    VLM_agent.train_model()
                    if step > total_rehearsal_steps and args.loss_type == "similarity":
                        if args.memory_ablation != 'source_only':
                            replay_buffer.train_memory(
                                step, L, task_name, VLM_agent, current_task_only=True
                            )
                            utils.save_memory_snapshot_if_available(
                                replay_buffer, target_memory_dir, step, stage='target'
                            )
                        if args.memory_ablation in {'both', 'source_only'} and not source_memory_cleared:
                            replay_buffer.refresh_memory_features(VLM_agent, task_names=args.source_tasks)
                    replay_buffer.reset_ft_data()
                    VLM_agent.reset_data()
                    step_ft = 0
                    target_agent.save(model_dir, step)
                    L.log('train/get_ft_count', VLM_agent.get_ft_count(), step)
                else:
                    replay_buffer.reset_ft_data()
                    VLM_agent.reset_data()
                    step_ft = 0
                    print("No need ft!!!, may error")
            step_ft += 1

        obs = next_obs
        episode_step += 1
        target_step = relative_step + 1
        if target_step in periodic_eval_step_set:
            target_agent.save(model_dir, f"target_{target_step}")
            print(f"========== Saved target checkpoint at {target_step} steps ==========")

    target_agent.save_latest(model_dir, task_name)
    if args.final_eval_only:
        if not args.save_model:
            raise ValueError('--final_eval_only requires --save_model')
        target_agent.load_best(model_dir, task_name)
        evaluate(env, args, target_agent, video, args.num_eval_episodes, L, "best",
                 env_name2id=env_name2id, res_dir=res_dir, task_name=task_name)
    elif periodic_eval_steps:
        for checkpoint_step in periodic_eval_steps:
            target_agent.load(model_dir, f"target_{checkpoint_step}")
            evaluate(env, args, target_agent, video, args.num_eval_episodes, L, checkpoint_step,
                     env_name2id=env_name2id, res_dir=res_dir, task_name=task_name)
    else:
        evaluate(env, args, target_agent, video, args.num_eval_episodes, L, args.target_steps,
                 env_name2id=env_name2id, res_dir=res_dir, task_name=task_name)
    if args.save_model and not args.final_eval_only:
        target_agent.load_best(model_dir, task_name)
        evaluate(env, args, target_agent, video, args.num_eval_episodes, L, "best",
                 env_name2id=env_name2id, res_dir=res_dir, task_name=task_name)
    for source_env in source_envs.values():
        if hasattr(source_env, 'close'):
            source_env.close()
    if hasattr(target_env, 'close'):
        target_env.close()


if __name__ == '__main__':
    main()



