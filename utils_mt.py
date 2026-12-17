import sys

import torch
import numpy as np
import os
import glob
import json 
import random
import subprocess
import datetime
import time
import math
import zlib
import torch.nn as nn
import gym
import os
from collections import Counter, deque
import numpy as np
import torch
import sys
from collections import OrderedDict
from gym.wrappers import ResizeObservation
import agent.augmentations as augmentations
from env_ids import metaworld_mt_10, carla_env_name2id, walker_env_name2id, manipulator_env_name2id, \
    quadruped_env_name2id, atari_env_name2id, atari_freeway_env_name2id, mixed_2d_env_name2id, \
    cross_domain_2d_carla_env_name2id
import re
from agent.memory_mechanism import MemoryMechanism_EASY
from omegaconf import OmegaConf

ModelType = torch.nn.Module
TensorType = torch.Tensor


class Linear(nn.Module):
    def __init__(
            self, num_experts: int, in_features: int, out_features: int, bias: bool = True
    ):
        """torch.nn.Linear layer extended for use as a mixture of experts.

        Args:
            num_experts (int): number of experts in the mixture.
            in_features (int): size of each input sample for one expert.
            out_features (int): size of each output sample for one expert.
            bias (bool, optional): if set to ``False``, the layer will
                not learn an additive bias. Defaults to True.
        """
        super().__init__()
        self.num_experts = num_experts
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.rand(self.num_experts, self.in_features, self.out_features)
        )
        if bias:
            self.bias = nn.Parameter(torch.rand(self.num_experts, 1, self.out_features))
            self.use_bias = True
        else:
            self.use_bias = False

    def forward(self, x: TensorType) -> TensorType:
        if self.use_bias:
            return x.matmul(self.weight) + self.bias
        else:
            return x.matmul(self.weight)

    def extra_repr(self) -> str:
        return f"num_experts={self.num_experts}, in_features={self.in_features}, out_features={self.out_features}, bias={self.use_bias}"


def weight_init_linear(m: ModelType):
    assert isinstance(m.weight, TensorType)
    nn.init.xavier_uniform_(m.weight)
    assert isinstance(m.bias, TensorType)
    nn.init.zeros_(m.bias)


def weight_init_conv(m: ModelType):
    # delta-orthogonal init from https://arxiv.org/pdf/1806.05393.pdf
    assert isinstance(m.weight, TensorType)
    assert m.weight.size(2) == m.weight.size(3)
    m.weight.data.fill_(0.0)
    if hasattr(m.bias, "data"):
        m.bias.data.fill_(0.0)  # type: ignore[operator]
    mid = m.weight.size(2) // 2
    gain = nn.init.calculate_gain("relu")
    assert isinstance(m.weight, TensorType)
    nn.init.orthogonal_(m.weight.data[:, :, mid, mid], gain)


def weight_init_moe_layer(m: ModelType):
    assert isinstance(m.weight, TensorType)
    for i in range(m.weight.shape[0]):
        nn.init.xavier_uniform_(m.weight[i])
    assert isinstance(m.bias, TensorType)
    nn.init.zeros_(m.bias)


def weight_init(m: ModelType):
    """Custom weight init for Conv2D and Linear layers."""
    if isinstance(m, nn.Linear):
        weight_init_linear(m)
    elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        weight_init_conv(m)
    elif isinstance(m, Linear):
        weight_init_moe_layer(m)


class eval_mode(object):
    def __init__(self, *models):
        self.models = models

    def __enter__(self):
        self.prev_states = []
        for model in self.models:
            self.prev_states.append(model.training)
            model.train(False)

    def __exit__(self, *args):
        for model, state in zip(self.models, self.prev_states):
            model.train(state)
        return False


def soft_update_params(net, target_net, tau):
    for param, target_param in zip(net.parameters(), target_net.parameters()):
        target_param.data.copy_(
            tau * param.data + (1 - tau) * target_param.data
        )


def to_torch(xs, device):
    return tuple(torch.as_tensor(x, device=device) for x in xs)


def center_crop_images(image, output_size):
    h, w = image.shape[2:]
    new_h, new_w = output_size, output_size

    top = (h - new_h) // 2
    left = (w - new_w) // 2

    image = image[:, :, top:top + new_h, left:left + new_w]
    return image


def preprocess_obs(obs, bits=5):
    """Preprocessing image, see https://arxiv.org/abs/1807.03039."""
    bins = 2 ** bits
    assert obs.dtype == torch.float32
    if bits < 8:
        obs = torch.floor(obs / 2 ** (8 - bits))
    obs = obs / bins
    obs = obs + torch.rand_like(obs) / bins
    obs = obs - 0.5
    return obs


def center_crop_image(image, output_size):
    h, w = image.shape[1:]
    new_h, new_w = output_size, output_size

    top = (h - new_h) // 2
    left = (w - new_w) // 2

    image = image[:, top:top + new_h, left:left + new_w]
    return image


def center_translate(image, size):
    c, h, w = image.shape
    assert size >= h and size >= w
    outs = np.zeros((c, size, size), dtype=image.dtype)
    h1 = (size - h) // 2
    w1 = (size - w) // 2
    outs[:, h1:h1 + h, w1:w1 + w] = image
    return outs


class InverseSquareRootSchedule(object):

    def __init__(self, warmup_step=4e4):
        if warmup_step is None:
            self.warmup_step = warmup_step
        else:
            warmup_step = int(warmup_step)
            assert warmup_step > 0 and isinstance(warmup_step, int)
            self.warmup_step = warmup_step
            init = 5e-4
            end = 1
            self.init_lr = init
            self.lr_step = (end - init) / warmup_step
            self.decay = warmup_step ** 0.5

    def step(self, step):
        if self.warmup_step is None:
            return 1
        else:
            if step < self.warmup_step:
                return self.init_lr + self.lr_step * step
            else:
                return self.decay * (step ** -0.5)


class AnneallingSchedule(object):
    def __init__(self, warmup_step=4e4):
        if warmup_step is None:
            self.warmup_step = warmup_step
        else:
            warmup_step = int(warmup_step)
            assert warmup_step > 0 and isinstance(warmup_step, int)
            self.warmup_step = warmup_step
            self.decay = warmup_step ** 0.5

    def step(self, step):
        if self.warmup_step is None:
            return 1
        else:
            if step < self.warmup_step:
                return 1
            else:
                return self.decay * (step ** -0.5)


class PositionalEmbedding(nn.Module):

    def __init__(self, d_model, max_len=128):
        super().__init__()

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, length):
        return self.pe[:, :length]


def to_categorical(value, limit=300):
    value = value.float()  # Avoid any fp16 shenanigans
    value = value.clamp(-limit, limit)
    distribution = torch.zeros(value.shape[0], (limit * 2 + 1),
                               device=value.device)
    lower = value.floor().long() + limit
    upper = value.ceil().long() + limit
    upper_weight = value % 1
    lower_weight = 1 - upper_weight
    distribution.scatter_add_(-1, lower.unsqueeze(-1),
                              lower_weight.unsqueeze(-1))
    distribution.scatter_add_(-1, upper.unsqueeze(-1),
                              upper_weight.unsqueeze(-1))
    return distribution


def maybe_transform(image, transform, alt_transform, p=0.8):
    processed_images = transform(image)
    if p >= 1:
        return processed_images
    else:
        base_images = alt_transform(image)
        mask = torch.rand((processed_images.shape[0], 1, 1, 1),
                          device=processed_images.device)
        mask = (mask < p).float()
        processed_images = mask * processed_images + (1 - mask) * base_images
        return processed_images


def infer_leading_dims(tensor, dim):
    """Looks for up to two leading dimensions in ``tensor``, before
    the data dimensions, of which there are assumed to be ``dim`` number.
    For use at beginning of model's ``forward()`` method, which should
    finish with ``restore_leading_dims()`` (see that function for help.)
    Returns:
    lead_dim: int --number of leading dims found.
    T: int --size of first leading dim, if two leading dims, o/w 1.
    B: int --size of first leading dim if one, second leading dim if two, o/w 1.
    shape: tensor shape after leading dims.
    """
    lead_dim = tensor.dim() - dim
    assert lead_dim in (0, 1, 2)
    if lead_dim == 2:
        T, B = tensor.shape[:2]
    else:
        T = 1
        B = 1 if lead_dim == 0 else tensor.shape[0]
    shape = tensor.shape[lead_dim:]
    return lead_dim, T, B, shape


def cat(x, y, axis=0):
    return torch.cat([x, y], axis=0)


def set_seed_everywhere(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def write_info(args, fp):
    data = {
        'timestamp': str(datetime.datetime.now()),
        'git': subprocess.check_output(["git", "describe", "--always"]).strip().decode(),
        'args': vars(args)
    }
    with open(fp, 'w') as f:
        json.dump(data, f, indent=4, separators=(',', ': '))


def load_config(key=None):
    path = os.path.join('setup', 'config.cfg')
    with open(path) as f:
        data = json.load(f)
    if key is not None:
        return data[key]
    return data


def make_dir(dir_path):
    try:
        os.makedirs(dir_path)
    except OSError:
        pass
    return dir_path


def _looks_like_hf_model_dir(path):
    if not path or not os.path.isdir(path):
        return False
    sentinel_files = (
        'config.json',
        'model.safetensors',
        'model.safetensors.index.json',
        'pytorch_model.bin',
        'pytorch_model.bin.index.json',
    )
    return any(os.path.exists(os.path.join(path, name)) for name in sentinel_files)


def parse_model_count_from_path(path):
    if not path:
        return 0
    match = re.search(r'model_(\d+)$', os.path.basename(os.path.normpath(path)))
    if match:
        return int(match.group(1))
    return 0


def find_latest_merged_model_path(path_hint):
    if not path_hint:
        return None
    if os.path.isfile(path_hint):
        path_hint = os.path.dirname(path_hint)
    if _looks_like_hf_model_dir(path_hint):
        return path_hint
    if not os.path.isdir(path_hint):
        return None

    candidates = []
    source_model_dir = os.path.join(path_hint, 'model_source')
    if _looks_like_hf_model_dir(source_model_dir):
        return source_model_dir

    buffer_source_model_dir = os.path.join(path_hint, 'buffer', 'model_source')
    if _looks_like_hf_model_dir(buffer_source_model_dir):
        return buffer_source_model_dir

    direct_model_dir = os.path.join(path_hint, 'model')
    if _looks_like_hf_model_dir(direct_model_dir):
        candidates.append(direct_model_dir)

    buffer_model_dir = os.path.join(path_hint, 'buffer', 'model')
    if _looks_like_hf_model_dir(buffer_model_dir):
        candidates.append(buffer_model_dir)

    for candidate in glob.glob(os.path.join(path_hint, 'model_*')):
        if _looks_like_hf_model_dir(candidate):
            candidates.append(candidate)
    for candidate in glob.glob(os.path.join(path_hint, 'buffer', 'model_*')):
        if _looks_like_hf_model_dir(candidate):
            candidates.append(candidate)

    if not candidates:
        return None

    def _sort_key(candidate_path):
        parsed_count = parse_model_count_from_path(candidate_path)
        return (parsed_count, os.path.getmtime(candidate_path))

    return sorted(candidates, key=_sort_key)[-1]


def find_latest_memory_snapshot(path_hint):
    if not path_hint:
        return None
    if os.path.isfile(path_hint):
        return path_hint if os.path.exists(path_hint) else None
    if not os.path.isdir(path_hint):
        return None

    def _find_in_dir(candidate_dir):
        if not os.path.isdir(candidate_dir):
            return None
        latest_manifest = os.path.join(candidate_dir, 'latest_memory.json')
        if os.path.exists(latest_manifest):
            try:
                with open(latest_manifest, 'r', encoding='utf-8') as f:
                    payload = json.load(f)
                snapshot_path = payload.get('memory_path')
                if snapshot_path and os.path.exists(snapshot_path):
                    return snapshot_path
                if snapshot_path:
                    local_snapshot_path = os.path.join(candidate_dir, os.path.basename(snapshot_path))
                    if os.path.exists(local_snapshot_path):
                        return local_snapshot_path
            except Exception:
                pass

        candidates = glob.glob(os.path.join(candidate_dir, '*.pkl'))
        if not candidates:
            return None
        return sorted(candidates, key=os.path.getmtime)[-1]

    norm_path = os.path.normpath(path_hint)
    candidate_dirs = [
        norm_path,
        os.path.join(norm_path, 'buffer', 'memory_source'),
        os.path.join(norm_path, 'buffer', 'memory'),
        os.path.join(norm_path, 'buffer', 'memory_target'),
        os.path.join(norm_path, 'memory_source'),
        os.path.join(norm_path, 'memory'),
        os.path.join(norm_path, 'memory_target'),
    ]

    for candidate_dir in candidate_dirs:
        snapshot_path = _find_in_dir(candidate_dir)
        if snapshot_path is not None:
            return snapshot_path

    if os.path.basename(norm_path) == 'memory':
        fallback_dir = os.path.join(os.path.dirname(norm_path), 'memory_source')
        if os.path.isdir(fallback_dir):
            return _find_in_dir(fallback_dir)

    return None


def find_resume_model_dir(path_hint):
    if not path_hint:
        return None

    current = os.path.abspath(path_hint)
    if os.path.isfile(current):
        current = os.path.dirname(current)

    if os.path.basename(current) == 'model' and os.path.isdir(current):
        return current

    visited = set()
    search_roots = [current]
    parent = current
    for _ in range(4):
        parent = os.path.dirname(parent)
        if not parent or parent in visited:
            break
        visited.add(parent)
        search_roots.append(parent)

    for root in search_roots:
        candidate = os.path.join(root, 'model')
        if os.path.isdir(candidate):
            return candidate

    return None


def find_latest_vlm_buffer_snapshot(path_hint):
    if not path_hint:
        return None
    if os.path.isfile(path_hint):
        return path_hint if os.path.exists(path_hint) else None
    if not os.path.isdir(path_hint):
        return None

    def _find_in_dir(candidate_dir):
        if not os.path.isdir(candidate_dir):
            return None
        latest_manifest = os.path.join(candidate_dir, 'latest_vlm_buffer.json')
        if os.path.exists(latest_manifest):
            try:
                with open(latest_manifest, 'r', encoding='utf-8') as f:
                    payload = json.load(f)
                snapshot_path = payload.get('vlm_buffer_path')
                if snapshot_path and os.path.exists(snapshot_path):
                    return snapshot_path
                if snapshot_path:
                    local_snapshot_path = os.path.join(candidate_dir, os.path.basename(snapshot_path))
                    if os.path.exists(local_snapshot_path):
                        return local_snapshot_path
            except Exception:
                pass

        candidates = glob.glob(os.path.join(candidate_dir, '*.pkl'))
        if not candidates:
            return None
        return sorted(candidates, key=os.path.getmtime)[-1]

    norm_path = os.path.normpath(path_hint)
    candidate_dirs = [
        norm_path,
        os.path.join(norm_path, 'buffer'),
    ]

    for candidate_dir in candidate_dirs:
        snapshot_path = _find_in_dir(candidate_dir)
        if snapshot_path is not None:
            return snapshot_path

    return None


def save_memory_snapshot_if_available(replay_buffer, memory_dir, step, stage='target'):
    if not hasattr(replay_buffer, 'save_memory'):
        return None
    started_at = time.perf_counter()
    snapshot_path = replay_buffer.save_memory(memory_dir, step=step, stage=stage)
    if snapshot_path is None:
        return None

    latest_manifest = os.path.join(memory_dir, 'latest_memory.json')
    payload = {
        'memory_path': snapshot_path,
        'step': int(step),
        'stage': stage,
        'saved_at': time.time(),
    }
    with open(latest_manifest, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    profiler = getattr(replay_buffer, 'cost_profiler', None)
    if profiler is not None:
        memory_dict = getattr(getattr(replay_buffer, 'memory', None), 'memory', {})
        profiler.record_duration(
            'memory_snapshot_save', time.perf_counter() - started_at,
            items=len(memory_dict.get('indices', [])),
            details={'snapshot_path': snapshot_path, 'stage': stage, 'step': int(step)},
        )
    return snapshot_path


def load_memory_snapshot_if_available(replay_buffer, path_hint):
    if not hasattr(replay_buffer, 'load_memory'):
        return None
    snapshot_path = find_latest_memory_snapshot(path_hint)
    if snapshot_path is None:
        return None
    replay_buffer.load_memory(snapshot_path)
    return snapshot_path


def clear_task_memories_if_available(replay_buffer, task_names, step=None, reason=""):
    if (
        replay_buffer is None
        or not hasattr(replay_buffer, 'memory')
        or not hasattr(replay_buffer.memory, 'clear_task_memory')
    ):
        return False

    task_names = list(task_names or [])
    if len(task_names) == 0:
        return False

    before = len(replay_buffer.memory) if hasattr(replay_buffer.memory, '__len__') else None
    for task_name in task_names:
        replay_buffer.memory.clear_task_memory(task_name)
    after = len(replay_buffer.memory) if hasattr(replay_buffer.memory, '__len__') else None
    profiler = getattr(replay_buffer, 'cost_profiler', None)
    if profiler is not None and before is not None and after is not None:
        entries_by_task = dict(Counter(
            str(x) for x in replay_buffer.memory.memory.get('task_names', [])
        ))
        profiler.record_memory_growth(
            operation='memory_clear', step=0 if step is None else step,
            task=','.join(str(x) for x in task_names), duration_s=0.0,
            entries_before=before, entries_after=after,
            entries_by_task=entries_by_task, memory_object=replay_buffer.memory,
        )

    step_msg = "" if step is None else f" at step={step}"
    count_msg = "" if before is None or after is None else f", memory_len {before}->{after}"
    reason_msg = "" if not reason else f", reason={reason}"
    print(f"========== Cleared task memories{step_msg}: {task_names}{count_msg}{reason_msg} ==========")
    return True


def save_vlm_buffer_snapshot_if_available(replay_buffer, vlm_buffer_dir, step, stage='target'):
    if not hasattr(replay_buffer, 'save_vlm_buffer'):
        return None
    snapshot_path = replay_buffer.save_vlm_buffer(vlm_buffer_dir, step=step, stage=stage)
    if snapshot_path is None:
        return None

    latest_manifest = os.path.join(vlm_buffer_dir, 'latest_vlm_buffer.json')
    payload = {
        'vlm_buffer_path': snapshot_path,
        'step': int(step),
        'stage': stage,
        'saved_at': time.time(),
    }
    with open(latest_manifest, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    return snapshot_path


def load_vlm_buffer_snapshot_if_available(replay_buffer, path_hint):
    if not hasattr(replay_buffer, 'load_vlm_buffer'):
        return None
    snapshot_path = find_latest_vlm_buffer_snapshot(path_hint)
    if snapshot_path is None:
        return None
    replay_buffer.load_vlm_buffer(snapshot_path)
    return snapshot_path


def listdir(dir_path, filetype='jpg', sort=True):
    fpath = os.path.join(dir_path, f'*.{filetype}')
    fpaths = glob.glob(fpath, recursive=True)
    if sort:
        return sorted(fpaths)
    return fpaths


def prefill_memory(obses, capacity, obs_shape):
    """Reserves memory for replay buffer"""
    c, h, w = obs_shape
    for _ in range(capacity):
        frame = np.ones((3, h, w), dtype=np.uint8)
        obses.append(frame)
    return obses


class MultiTaskReplayBuffer(object):
    def __init__(self, obs_shape, action_shape, capacity, batch_size, device, num_tasks, image_size=108,
                 pre_image_size=100, env_name="carla",
                 mem_capacity=1000, mem_topk=500, Loss_type="", should_use_rehearsal=False, should_vlm_buffer=False,
                 retrieval_similarity_threshold=0.93, memory_merge_similarity_threshold=0.97):
        self.capacity = capacity
        self.obs_shape = obs_shape
        self.action_shape = action_shape
        self.batch_size = batch_size
        self.device = device
        self.image_size = image_size
        self.pre_image_size = pre_image_size
        self.retrieval_similarity_threshold = float(retrieval_similarity_threshold)
        self.memory_merge_similarity_threshold = float(memory_merge_similarity_threshold)
        if not 0.0 <= self.memory_merge_similarity_threshold <= 1.0:
            raise ValueError('memory_merge_similarity_threshold must be in [0, 1]')
        self.num_tasks = num_tasks
        self.all_final_indices = None
        self.memory_final_indices = None
        self.if_rehearsal_ratio_is_last = 0

        # === Original buffer ===
        obs_dtype = np.float32 if len(obs_shape) == 1 else np.uint8
        self.obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.next_obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.empty((capacity, *action_shape), dtype=np.float32)
        self.vlm_actions = np.empty((capacity, *action_shape), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.not_dones = np.empty((capacity, 1), dtype=np.float32)
        self.task_id = np.empty((capacity, 1), dtype=np.int32)
        self.similarity = np.empty((capacity, 1), dtype=np.float32)

        self.Loss_type = Loss_type
        if self.Loss_type == "expert":
            self.last_vis_feat = torch.rand(1, 100).to(self.device)
        else:
            self.last_vis_feat = torch.rand(1, 2048).to(self.device)

        # Features and corresponding tasks for all tasks
        self.vis_feat_all_task = []
        self.task_name_all_task = []

        #
        self.last_sim_value = 0
        self.should_use_rehearsal = should_use_rehearsal
        rehearsal_capacity = capacity
        self.rehearsal_capacity = rehearsal_capacity
        self.rehearsal_env_obses = None
        self.rehearsal_next_env_obses = None
        self.rehearsal_actions = None
        self.rehearsal_vlm_actions = None
        self.rehearsal_rewards = None
        self.rehearsal_not_dones = None
        self.rehearsal_task_id = None
        self.rehearsal_similarity = None
        self.rehearsal_idx = 0
        self.rehearsal_full = False
        if self.should_use_rehearsal:
            print('=========== Replay Buffer will use Rehearsal Strategy ===========')
            self.rehearsal_env_obses = np.empty((rehearsal_capacity, *obs_shape), dtype=obs_dtype)
            self.rehearsal_next_env_obses = np.empty((rehearsal_capacity, *obs_shape), dtype=obs_dtype)
            self.rehearsal_actions = np.empty((rehearsal_capacity, *action_shape), dtype=np.float32)
            self.rehearsal_vlm_actions = np.empty((rehearsal_capacity, *action_shape), dtype=np.float32)
            self.rehearsal_rewards = np.empty((rehearsal_capacity, 1), dtype=np.float32)
            self.rehearsal_not_dones = np.empty((rehearsal_capacity, 1), dtype=np.float32)
            self.rehearsal_task_id = np.empty((rehearsal_capacity, 1), dtype=np.int32)
            self.rehearsal_similarity = np.empty((rehearsal_capacity, 1), dtype=np.float32)
            self.rehearsal_idx = 0
            self.rehearsal_full = False
                
            # Similarity threshold used when deciding whether a new feature is
            # merged/deduplicated in memory. This is independent of retrieval.
            self.weight_memory = self.memory_merge_similarity_threshold
            if self.Loss_type == "expert": 
                self.memory = MemoryMechanism_EASY(
                    max_memory_size=capacity,
                    vis_similarity_threshold=self.weight_memory,  # Threshold for inserting experiences
                    task_similarity_threshold=self.weight_memory,  # Threshold for inserting experiences
                    merge_strategy="centroid",  # Threshold for inserting experiences
                    #
                    retrieval_mode="dual",  # Retrieval threshold for dual-feature queries
                    # dual_retrieval_operator="concat",  # Require both feature thresholds for retrieval
                    dual_retrieval_operator="and",  # Require either feature threshold for retrieval
                    vis_weight=0.7,  # dual_retrieval_operator=weight (weighted retrieval)
                    task_weight=0.3,  # dual_retrieval_operator=weight (weighted retrieval)
                    device=device
                )
            else:
                self.memory = MemoryMechanism_EASY(
                    max_memory_size=capacity,
                    vis_similarity_threshold=self.weight_memory,  # Threshold for inserting experiences
                    task_similarity_threshold=self.weight_memory,  # Threshold for inserting experiences
                    merge_strategy="centroid",  # Threshold for inserting experiences
                    #
                    retrieval_mode="dual",  # Retrieval threshold for dual-feature queries
                    dual_retrieval_operator="concat",  # Require both feature thresholds for retrieval
                    # dual_retrieval_operator="or",  # Require either feature threshold for retrieval
                    vis_weight=0.7,  # dual_retrieval_operator=weight (weighted retrieval)
                    task_weight=0.3,  # dual_retrieval_operator=weight (weighted retrieval)
                    device=device
                )

        # Initialize
        self.should_vlm_buffer = should_vlm_buffer
        if self.should_vlm_buffer:
            self.vlm_buffer = VLMBatchSampler(
                obs_shape=obs_shape,
                per_task_capacity=2000,
                batch_size=1000,
                device=device,
                env_name=env_name,
                discount=0.99
            )

        # Original task-specific data
        if self.should_use_rehearsal:
            self.vlm_obses_ft = []
            self.vlm_ego_ft = []
            self.obses_ft = np.empty((self.capacity, *obs_shape), dtype=obs_dtype)
            self.next_obses_ft = np.empty((self.capacity, *obs_shape), dtype=obs_dtype)
            self.task_name_ft = []
            self.rl_actions_ft = []
            self.vlm_actions_ft = []
            self.ft_idx = 0
            self.ft_full = False
            self._ft_cache_full_warned = False
        self.rewards_ft = []
        self.returns_ft = []
        self.not_done_ft = []
        self.not_done_one_episode = []
        self.rewards_one_episode = []
        self._ft_skip_episode_prefix = 0
        self.memory_count = 0
        self.cost_profiler = None

        # env mapping
        self.env_name = env_name
        if env_name == "carla":
            self.env_name2id = carla_env_name2id
        elif env_name == "metaworld":
            self.env_name2id = metaworld_mt_10
        elif env_name == "walker":
            self.env_name2id = walker_env_name2id
        elif env_name == "manipulator":
            self.env_name2id = manipulator_env_name2id
        elif env_name == "quadruped":
            self.env_name2id = quadruped_env_name2id
        elif env_name == "mixed_2d":
            self.env_name2id = mixed_2d_env_name2id
        elif env_name == "cross_domain_2d_carla":
            self.env_name2id = cross_domain_2d_carla_env_name2id
        elif env_name == "atari":
            self.env_name2id = atari_env_name2id
        elif env_name == "atari_freeway":
            self.env_name2id = atari_freeway_env_name2id

        else:
            print("env_name error")
            sys.exit()

        self.idx = 0
        self.full = False

    def clear(self):
        """
        Reset the replay buffer to its initial empty state,
        as if no data has ever been added.
        """
        # Clear standard replay buffer fields

        # Clear storage arrays (assuming they are pre-allocated lists or arrays)
        # If using list-based buffers:
        obs_dtype = np.float32 if len(self.obs_shape) == 1 else np.uint8
        self.obses = np.empty((self.capacity, *self.obs_shape), dtype=obs_dtype)
        self.next_obses = np.empty((self.capacity, *self.obs_shape), dtype=obs_dtype)
        self.actions = np.empty((self.capacity, *self.action_shape), dtype=np.float32)
        self.rewards = np.empty((self.capacity, 1), dtype=np.float32)
        self.not_dones = np.empty((self.capacity, 1), dtype=np.float32)
        self.vlm_actions = np.empty((self.capacity, *self.action_shape), dtype=np.float32)
        self.task_id = np.empty((self.capacity, 1), dtype=np.int32)
        self.similarity = np.empty((self.capacity, 1), dtype=np.float32)
        self.idx = 0
        self.full = False

        if self.Loss_type == "expert":
            self.last_vis_feat = torch.rand(1, 100).to(self.device)
        else:
            self.last_vis_feat = torch.rand(1, 2048).to(self.device)

        # if self.should_use_rehearsal and self.env_name != "carla":
        if self.should_use_rehearsal:
            self.rehearsal_env_obses = np.empty((self.rehearsal_capacity, *self.obs_shape), dtype=obs_dtype)
            self.rehearsal_next_env_obses = np.empty((self.rehearsal_capacity, *self.obs_shape), dtype=obs_dtype)
            self.rehearsal_actions = np.empty((self.rehearsal_capacity, *self.action_shape), dtype=np.float32)
            self.rehearsal_vlm_actions = np.empty((self.rehearsal_capacity, *self.action_shape), dtype=np.float32)
            self.rehearsal_rewards = np.empty((self.rehearsal_capacity, 1), dtype=np.float32)
            self.rehearsal_not_dones = np.empty((self.rehearsal_capacity, 1), dtype=np.float32)
            self.rehearsal_task_id = np.empty((self.rehearsal_capacity, 1), dtype=np.int32)
            self.rehearsal_similarity = np.empty((self.rehearsal_capacity, 1), dtype=np.float32)
            self.rehearsal_idx = 0
            self.rehearsal_full = False

        if self.should_use_rehearsal:
            self.vlm_obses_ft.clear()
            self.vlm_ego_ft.clear()
            self.obses_ft = np.empty((self.capacity, *self.obs_shape), dtype=obs_dtype)
            self.next_obses_ft = np.empty((self.capacity, *self.obs_shape), dtype=obs_dtype)
            self.task_name_ft.clear()
            self.rl_actions_ft.clear()
            self.vlm_actions_ft.clear()
            self.ft_idx = 0
            self.ft_full = False
            self._ft_cache_full_warned = False
        self.rewards_ft.clear()
        self.returns_ft.clear()
        self.not_done_ft.clear()
        self.not_done_one_episode = []
        self.rewards_one_episode = []
        self._ft_skip_episode_prefix = 0

    def cal_return(self, discount):
        returns = []
        future_return = 0.0
        for r, not_done in zip(reversed(self.rewards_one_episode), reversed(self.not_done_one_episode)):
            future_return = r + discount * future_return * not_done
            returns.insert(0, future_return)
        if self._ft_skip_episode_prefix:
            returns = returns[self._ft_skip_episode_prefix:]
            self._ft_skip_episode_prefix = 0
        self.not_done_one_episode.clear()
        self.rewards_one_episode.clear()
        self.returns_ft.extend(returns)

    def reset_ft_data(self, align_episode_returns=True):
        # FT samples collected before a mid-episode reset are discarded.
        # Drop their return-to-go values when that episode eventually ends.
        if align_episode_returns:
            self._ft_skip_episode_prefix = len(self.rewards_one_episode)
        if self.should_use_rehearsal:
            obs_dtype = np.float32 if len(self.obs_shape) == 1 else np.uint8
            self.vlm_obses_ft.clear()
            self.obses_ft = np.empty((self.capacity, *self.obs_shape), dtype=obs_dtype)
            self.next_obses_ft = np.empty((self.capacity, *self.obs_shape), dtype=obs_dtype)
            self.task_name_ft.clear()
            self.rl_actions_ft.clear()
            self.vlm_actions_ft.clear()
            self.ft_idx = 0
            self.ft_full = False
            self._ft_cache_full_warned = False
        self.not_done_ft.clear()
        self.rewards_ft.clear()
        self.returns_ft.clear()

    def set_last_vis_feat(self, vis_feat):
        self.last_vis_feat = vis_feat

    def set_cost_profiler(self, profiler):
        self.cost_profiler = profiler
    
    def _align_ft_data_lengths(self, caller="filter"):
        lengths = [
            len(self.returns_ft),
            len(self.rewards_ft),
            len(self.not_done_ft),
        ]
        if self.should_use_rehearsal:
            lengths.extend([
                len(self.vlm_obses_ft),
                len(self.vlm_ego_ft),
                min(len(self.obses_ft), self.capacity),
                min(len(self.next_obses_ft), self.capacity),
                len(self.task_name_ft),
                len(self.rl_actions_ft),
                len(self.vlm_actions_ft),
            ])
        min_len = min(lengths) if lengths else 0
        if any(length != min_len for length in lengths):
            print(f"Warning: {caller} FT data length mismatch {lengths}; truncate to {min_len}.")

        self.returns_ft = self.returns_ft[:min_len]
        self.rewards_ft = self.rewards_ft[:min_len]
        self.not_done_ft = self.not_done_ft[:min_len]

        if self.should_use_rehearsal:
            self.vlm_obses_ft = self.vlm_obses_ft[:min_len]
            self.vlm_ego_ft = self.vlm_ego_ft[:min_len]
            self.task_name_ft = self.task_name_ft[:min_len]
            self.rl_actions_ft = self.rl_actions_ft[:min_len]
            self.vlm_actions_ft = self.vlm_actions_ft[:min_len]

            obs_dtype = np.float32 if len(self.obs_shape) == 1 else np.uint8
            if len(self.obses_ft) < self.capacity:
                restored_obses = np.empty((self.capacity, *self.obs_shape), dtype=obs_dtype)
                restored_obses[:len(self.obses_ft)] = self.obses_ft
                self.obses_ft = restored_obses
            if len(self.next_obses_ft) < self.capacity:
                restored_next_obses = np.empty((self.capacity, *self.obs_shape), dtype=obs_dtype)
                restored_next_obses[:len(self.next_obses_ft)] = self.next_obses_ft
                self.next_obses_ft = restored_next_obses
            was_full = getattr(self, 'ft_full', False)
            self.ft_idx = min_len
            self.ft_full = was_full or min_len >= self.capacity

        return min_len

    def add(self, obs, RL_action, VLM_action, select_reward, reward, next_obs, done, vlm_obs,
            task_name, vis_feat, task_feat, step=0, total_rehearsal_steps=0, use_action_loss=False,
            ego_state=None):
        global len
        np.copyto(self.actions[self.idx], RL_action)
        np.copyto(self.rewards[self.idx], reward)
        np.copyto(self.not_dones[self.idx], not done)
        np.copyto(self.vlm_actions[self.idx], VLM_action)
        np.copyto(self.obses[self.idx], obs)
        np.copyto(self.next_obses[self.idx], next_obs)
        np.copyto(self.task_id[self.idx], self.env_name2id[task_name])

        accepted_ft_sample = True
        if self.should_use_rehearsal:
            if self.ft_full:
                accepted_ft_sample = False
                if not self._ft_cache_full_warned:
                    print(
                        f"Warning: FT cache reached capacity={self.capacity}; "
                        "skip new FT samples until reset_ft_data()."
                    )
                    self._ft_cache_full_warned = True
            else:
                ft_idx = self.ft_idx
                self.vlm_obses_ft.append(vlm_obs)
                self.vlm_ego_ft.append(ego_state)
                np.copyto(self.obses_ft[ft_idx], obs)
                np.copyto(self.next_obses_ft[ft_idx], next_obs)
                self.task_name_ft.append(task_name)
                self.rl_actions_ft.append(RL_action)
                self.vlm_actions_ft.append(VLM_action)
                self.ft_idx += 1
                if self.ft_idx >= self.capacity:
                    self.ft_full = True
                    if not done:
                        self.not_done_one_episode.clear()
                        self.rewards_one_episode.clear()
                        accepted_ft_sample = False

        if (not self.should_use_rehearsal) or accepted_ft_sample:
            self.not_done_ft.append(not done)
            self.rewards_ft.append(reward)
            self.not_done_one_episode.append(not done)
            self.rewards_one_episode.append(select_reward)

        if self.memory_count >= 1 and use_action_loss is True and not getattr(
                self, 'disable_memory_retrieval', False):
            # Retrieval
            retrieval_started_at = time.perf_counter()
            vis_feat = vis_feat.squeeze(0)
            if task_feat is not None:
                task_feat = task_feat.squeeze(0)
            experiences, similarities = self.memory.retrieve_by_features(
                vis_feat=vis_feat,
                task_feat=task_feat,
                k=1,
                vis_similarity_threshold=self.retrieval_similarity_threshold,
                task_similarity_threshold=self.retrieval_similarity_threshold,
                return_similarity=True
            )
            retrieval_duration_s = time.perf_counter() - retrieval_started_at
            # Random retrieval ignores similarity thresholds
            # experiences, similarities = self.memory.retrieve_randomly(
            #     vis_feat=vis_feat,
            #     task_feat=task_feat,
            #     k=1,
            #     return_similarity=True
            # )
            # Retrieve by visual features alone
            # experiences, similarities = self.memory.retrieve_by_feature(
            #     vis_feat=vis_feat,
            #     k=1,
            #     similarity_threshold=0.93,
            #     return_similarity=True
            # )
            # Retrieve by task features alone
            # experiences, similarities = self.memory.retrieve_by_task_feature(
            #     task_feat=task_feat,
            #     k=1,
            #     similarity_threshold=0.93,
            #     return_similarity=True
            # )

            if similarities is not None and len(similarities) > 0:
                sim_value = np.max(similarities)
                # if self.Loss_type != "expert":
                #     debug_parts = [f"memory_len={len(self.memory)}"]
                #     try:
                #         vis_sims = self.memory._calculate_similarities(
                #             vis_feat, self.memory.memory['vis_feats'], self.memory.vis_faiss_index, "vis"
                #         )
                #         debug_parts.append(f"max_vis={float(np.max(vis_sims)):.4f}")
                #     except Exception as exc:
                #         debug_parts.append(f"max_vis=err:{exc}")
                #     try:
                #         if task_feat is not None:
                #             task_sims = self.memory._calculate_similarities(
                #                 task_feat, self.memory.memory['task_feats'], self.memory.task_faiss_index, "task"
                #             )
                #             debug_parts.append(f"max_task={float(np.max(task_sims)):.4f}")
                #     except Exception as exc:
                #         debug_parts.append(f"max_task=err:{exc}")
                #     debug_parts.append(f"operator={getattr(self.memory, 'dual_retrieval_operator', 'unknown')}")
                #     print(f"step:{step}, Found a match with similarity {float(sim_value):.4f} ({', '.join(debug_parts)})")
            else:
                # No entry passed the threshold. sim_value keeps the unfiltered
                # best-match score for training bookkeeping; the profiler below
                # independently logs visual/task/total similarities from the
                # full memory so miss rows never fall back to a zero placeholder.
                try:
                    sim_value = self.memory.best_similarity_unfiltered(
                        vis_feat=vis_feat, task_feat=task_feat)
                except Exception:
                    sim_value = 0
                if self.Loss_type != "expert":
                    debug_parts = [f"memory_len={len(self.memory)}"]
                    try:
                        vis_sims = self.memory._calculate_similarities(
                            vis_feat, self.memory.memory['vis_feats'], self.memory.vis_faiss_index, "vis"
                        )
                        debug_parts.append(f"max_vis={float(np.max(vis_sims)):.4f}")
                    except Exception as exc:
                        debug_parts.append(f"max_vis=err:{exc}")
                    try:
                        if task_feat is not None:
                            task_sims = self.memory._calculate_similarities(
                                task_feat, self.memory.memory['task_feats'], self.memory.task_faiss_index, "task"
                            )
                            debug_parts.append(f"max_task={float(np.max(task_sims)):.4f}")
                    except Exception as exc:
                        debug_parts.append(f"max_task=err:{exc}")
                    debug_parts.append(f"operator={getattr(self.memory, 'dual_retrieval_operator', 'unknown')}")
                    print(f"step:{step}, 警告: 没有找到相似经验，未过滤最高相似度={float(sim_value):.4f} ({', '.join(debug_parts)})")
            if self.cost_profiler is not None:
                memory_task_count = len(set(str(x) for x in self.memory.memory.get('task_names', [])))
                logged_similarity = float(sim_value)
                similarity_min = None
                similarity_mean = None
                visual_similarity = None
                visual_similarity_min = None
                visual_similarity_mean = None
                task_similarity = None
                task_similarity_min = None
                task_similarity_mean = None
                try:
                    vis_np = (vis_feat.detach().cpu().numpy() if torch.is_tensor(vis_feat)
                              else np.asarray(vis_feat))
                    task_np = (task_feat.detach().cpu().numpy() if torch.is_tensor(task_feat)
                               else np.asarray(task_feat)) if task_feat is not None else None
                    all_vis = np.asarray(self.memory.memory['vis_feats'], dtype='float32')
                    if task_np is not None and len(self.memory.memory['task_feats']):
                        all_task = np.asarray(self.memory.memory['task_feats'], dtype='float32')
                        query = np.concatenate([vis_np.reshape(-1), task_np.reshape(-1)]).astype('float32').reshape(1, -1)
                        all_concat = np.concatenate([all_vis, all_task], axis=1)
                        concat_sims = self.memory._calculate_cosine_similarities(query, all_concat)
                        if len(concat_sims):
                            logged_similarity = float(np.max(concat_sims))
                            similarity_min = float(np.min(concat_sims))
                            similarity_mean = float(np.mean(concat_sims))
                    else:
                        concat_sims = self.memory._calculate_cosine_similarities(
                            vis_np.astype('float32').reshape(1, -1), all_vis)
                        if len(concat_sims):
                            logged_similarity = float(np.max(concat_sims))
                            similarity_min = float(np.min(concat_sims))
                            similarity_mean = float(np.mean(concat_sims))
                except Exception:
                    similarity_min = None
                    similarity_mean = None
                try:
                    visual_sims = self.memory._calculate_similarities(
                        vis_feat, self.memory.memory['vis_feats'], self.memory.vis_faiss_index, "vis")
                    if len(visual_sims):
                        visual_similarity = float(np.max(visual_sims))
                        visual_similarity_min = float(np.min(visual_sims))
                        visual_similarity_mean = float(np.mean(visual_sims))
                except Exception:
                    visual_similarity = None
                    visual_similarity_min = None
                    visual_similarity_mean = None
                try:
                    if task_feat is not None:
                        task_sims = self.memory._calculate_similarities(
                            task_feat, self.memory.memory['task_feats'], self.memory.task_faiss_index, "task")
                        if len(task_sims):
                            task_similarity = float(np.max(task_sims))
                            task_similarity_min = float(np.min(task_sims))
                            task_similarity_mean = float(np.mean(task_sims))
                except Exception:
                    task_similarity = None
                    task_similarity_min = None
                    task_similarity_mean = None
                self.cost_profiler.record_retrieval(
                    duration_s=retrieval_duration_s,
                    hit=len(experiences) > 0,
                    similarity=logged_similarity,
                    memory_entries=len(self.memory),
                    step=step,
                    task=task_name,
                    retrieved_tasks=[exp.get('task_name') for exp in experiences],
                    retrieved_memory_ids=[exp.get('index') for exp in experiences],
                    retrieved_rewards=[float(exp.get('reward', 0.0)) for exp in experiences],
                    task_match=any(exp.get('task_name') == task_name for exp in experiences),
                    retrieval_mode=getattr(self.memory, 'retrieval_mode', None),
                    dual_retrieval_operator=getattr(self.memory, 'dual_retrieval_operator', None),
                    memory_task_count=memory_task_count,
                    visual_similarity=visual_similarity,
                    task_similarity=task_similarity,
                    similarity_min=similarity_min,
                    similarity_mean=similarity_mean,
                    visual_similarity_min=visual_similarity_min,
                    visual_similarity_mean=visual_similarity_mean,
                    task_similarity_min=task_similarity_min,
                    task_similarity_mean=task_similarity_mean,
                )
        else:
            experiences = []
            # Do not propagate a stale retrieval score to transitions for
            # which no fresh VLM inference and memory query were performed.
            # sim_value = self.last_sim_value
            sim_value = 0.0

        self.last_sim_value = sim_value

        if self.should_use_rehearsal and use_action_loss is True and not getattr(
                self, 'disable_retrieval_rehearsal', False):
            replay_experiences = experiences
            if getattr(self, 'rehearsal_target_memory_only', False):
                # Keep the full-memory retrieval above for actor guidance.
                # Select rehearsal entries independently from target memory,
                # so a higher-ranked source entry cannot hide a target entry.
                replay_experiences, _ = self.memory.retrieve_by_features(
                    vis_feat=vis_feat,
                    task_feat=task_feat,
                    k=1,
                    vis_similarity_threshold=self.retrieval_similarity_threshold,
                    task_similarity_threshold=self.retrieval_similarity_threshold,
                    return_similarity=True,
                    task_name_filter=task_name,
                )
            # Extract all fields from the most similar experience
            if len(replay_experiences) > 0:
                for exp in replay_experiences:
                    # first_exp = experiences[0]  # The first match is the most similar
                    # Extract individual fields
                    obs = exp['obs']
                    rl_action = exp['rl_action']
                    vlm_action = exp['vlm_action']
                    reward = exp['reward']
                    next_obs = exp['next_obs']
                    not_done = exp['not_dones']
                    task_name = exp['task_name']
                    similarity = exp['similarity']
                    self.add_to_rehearsal(obs, rl_action, vlm_action, reward, next_obs, not_done, task_name, similarity)

                self.last_vis_feat = vis_feat

        np.copyto(self.similarity[self.idx], sim_value)

        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0

    def add_to_rehearsal(self, obs, RL_action, VLM_action, reward, next_obs, not_done, task_name, similarity):
        '''
        Inputs: obs, acts, rews, dones from single environment
        Only used when rehearsal buffer exists

        '''
        # === Check for duplicate experiences ===
        # Count valid records in the rehearsal buffer
        if self.rehearsal_full:
            total = self.rehearsal_capacity
        else:
            total = self.rehearsal_idx

        # Check for an existing match on obs and RL_action
        found = False
        for i in range(total):
            # Compare obs exactly, including image observations
            if np.array_equal(self.rehearsal_env_obses[i], obs) and \
                    np.array_equal(self.rehearsal_actions[i], RL_action) and \
                    np.array_equal(self.rehearsal_rewards[i], reward):
                found = True
                break

        if found:
            # Skip duplicate experiences
            return

        np.copyto(self.rehearsal_env_obses[self.rehearsal_idx], obs)
        np.copyto(self.rehearsal_actions[self.rehearsal_idx], RL_action)
        np.copyto(self.rehearsal_vlm_actions[self.rehearsal_idx], VLM_action)
        np.copyto(self.rehearsal_rewards[self.rehearsal_idx], reward)
        np.copyto(self.rehearsal_next_env_obses[self.rehearsal_idx], next_obs)
        np.copyto(self.rehearsal_not_dones[self.rehearsal_idx], not_done)
        np.copyto(self.rehearsal_task_id[self.rehearsal_idx], self.env_name2id[task_name])
        np.copyto(self.rehearsal_similarity[self.rehearsal_idx], similarity)

        self.rehearsal_idx = (self.rehearsal_idx + 1) % self.rehearsal_capacity
        self.rehearsal_full = self.rehearsal_full or self.rehearsal_idx == 0

    def _get_idxs(self, n=None):
        if n is None:
            n = self.batch_size
        return np.random.randint(
            0, self.capacity if self.full else self.idx, size=n
        )

    def __sample__(self, n=None):
        idxs = self._get_idxs(n)
        obs = torch.as_tensor(self.obses[idxs], device=self.device).float()
        next_obs = torch.as_tensor(self.next_obses[idxs], device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs]).to(self.device)
        vlm_actions = torch.as_tensor(self.vlm_actions[idxs]).to(self.device)
        rewards = torch.as_tensor(self.rewards[idxs]).to(self.device)
        not_dones = torch.as_tensor(self.not_dones[idxs]).to(self.device)
        task_id = torch.as_tensor(self.task_id[idxs]).to(self.device)
        similarity = torch.as_tensor(self.similarity[idxs]).to(self.device)
        return obs, actions, vlm_actions, rewards, next_obs, not_dones, task_id, similarity

    def sample(self, n=None):
        obs, actions, vlm_actions, rewards, next_obs, not_dones, task_id, similarity = self.__sample__(n=n)
        return obs, actions, vlm_actions, rewards, next_obs, not_dones, task_id, similarity

    def sample_task(self, task_id, n=None, rad=False):
        """Sample a full standard-buffer batch for exactly one task."""
        size = self.capacity if self.full else self.idx
        if size <= 0:
            raise ValueError('Cannot sample from an empty replay buffer.')

        task_id = int(task_id)
        valid_task_ids = self.task_id[:size].reshape(-1)
        candidate_idxs = np.flatnonzero(valid_task_ids == task_id)
        if candidate_idxs.size == 0:
            available_ids, counts = np.unique(valid_task_ids, return_counts=True)
            available = {int(k): int(v) for k, v in zip(available_ids, counts)}
            raise ValueError(
                f'No transitions for task_id={task_id} in the standard replay buffer; '
                f'available_task_counts={available}'
            )

        sample_count = self.batch_size if n is None else n
        idxs = np.random.choice(candidate_idxs, size=sample_count, replace=True)
        obs = torch.as_tensor(self.obses[idxs], device=self.device).float()
        next_obs = torch.as_tensor(self.next_obses[idxs], device=self.device).float()
        if rad:
            obs = augmentations.random_crop(obs)
            next_obs = augmentations.random_crop(next_obs)
        actions = torch.as_tensor(self.actions[idxs]).to(self.device)
        vlm_actions = torch.as_tensor(self.vlm_actions[idxs]).to(self.device)
        rewards = torch.as_tensor(self.rewards[idxs]).to(self.device)
        not_dones = torch.as_tensor(self.not_dones[idxs]).to(self.device)
        sampled_task_ids = torch.as_tensor(self.task_id[idxs]).to(self.device)
        similarity = torch.as_tensor(self.similarity[idxs]).to(self.device)
        return obs, actions, vlm_actions, rewards, next_obs, not_dones, sampled_task_ids, similarity

    def sample_source_memory(self, target_task_id, n=None):
        """Sample critic transitions uniformly from saved source memory only."""
        if not self.should_use_rehearsal or not hasattr(self, 'memory'):
            raise RuntimeError('Source-memory sampling requires an enabled memory.')
        memory = self.memory.memory
        target_task_id = int(target_task_id)
        # Resolve the IDs once, before sampling. Retrieval memory can contain
        # target entries after the first fine-tuning update.
        memory_task_ids = np.asarray(
            [self.env_name2id[name] for name in memory['task_names']], dtype=np.int64
        )
        source_indices = np.flatnonzero(memory_task_ids != target_task_id)
        if source_indices.size == 0:
            raise RuntimeError('No source transitions are available in saved memory.')
        sample_count = self.batch_size if n is None else int(n)
        indices = np.random.choice(source_indices, size=sample_count, replace=True)
        sampled_task_ids = memory_task_ids[indices]
        if np.any(sampled_task_ids == target_task_id):
            raise RuntimeError(
                'Source-memory sampler selected target transitions: '
                f'target_task_id={target_task_id}, '
                f'sampled_task_ids={np.unique(sampled_task_ids).tolist()}'
            )

        def batch(field, dtype=None):
            values = np.stack([memory[field][int(idx)] for idx in indices])
            return torch.as_tensor(values, device=self.device, dtype=dtype)

        obs = batch('obs').float()
        actions = batch('rl_actions', torch.float32)
        rewards = batch('rewards', torch.float32).reshape(sample_count, 1)
        next_obs = batch('next_obs').float()
        not_dones = batch('not_dones', torch.float32).reshape(sample_count, 1)
        task_ids = torch.as_tensor(
            sampled_task_ids, device=self.device, dtype=torch.int32
        ).reshape(sample_count, 1)
        return obs, actions, rewards, next_obs, not_dones, task_ids

    def sample_with_rehearsal(self, aug_funcs=None, n=None, L=None, step=0, current_task_name="",
                              rehearsal_sample_ratio=0.3):
        if n is None:
            n = self.batch_size

        L.log('train/{}/rehearsal_sample_ratio'.format(current_task_name), rehearsal_sample_ratio, step)
        # Determine how many records to sample from the rehearsal buffer
        rehearsal_sample_count = int(n * rehearsal_sample_ratio)
        standard_sample_count = n

        # Sample from the rehearsal buffer
        # Compute the available sample count
        rehearsal_capacity_available = self.rehearsal_capacity if self.rehearsal_full else self.rehearsal_idx
        # print(f"------------rehearsal_len: {rehearsal_capacity_available}")
        L.log('train/{}/rehearsal_len'.format(current_task_name), rehearsal_capacity_available, step)

        # Check for available data
        if self.should_use_rehearsal and rehearsal_sample_count > 0 and rehearsal_capacity_available > 0:
            # Cap the sample count at the available size
            rehearsal_sample_count = min(rehearsal_sample_count, rehearsal_capacity_available)
            standard_sample_count = n - rehearsal_sample_count

            # Sample only when high = rehearsal_capacity_available > 0
            rehearsal_idxs = np.random.randint(
                0, rehearsal_capacity_available,
                size=rehearsal_sample_count
            )
            rehearsal_obs = self.rehearsal_env_obses[rehearsal_idxs]
            rehearsal_next_obs = self.rehearsal_next_env_obses[rehearsal_idxs]

            if aug_funcs:
                for aug, func in aug_funcs.items():
                    # apply crop and cutout first
                    if 'crop' in aug or 'cutout' in aug:
                        rehearsal_obs = func(rehearsal_obs)
                        rehearsal_next_obs = func(rehearsal_next_obs)
                    elif 'translate' in aug:
                        # pre_image_size must be smaller than image_size
                        og_obses = center_crop_images(rehearsal_obs, self.pre_image_size)
                        og_next_obses = center_crop_images(rehearsal_next_obs, self.pre_image_size)
                        rehearsal_obs, rndm_idxs = func(og_obses, self.image_size, return_random_idxs=True)
                        rehearsal_next_obs = func(og_next_obses, self.image_size, **rndm_idxs)

            rehearsal_obs = torch.as_tensor(rehearsal_obs, device=self.device).float()
            rehearsal_next_obs = torch.as_tensor(rehearsal_next_obs, device=self.device).float()
            rehearsal_actions = torch.as_tensor(self.rehearsal_actions[rehearsal_idxs]).to(self.device)
            rehearsal_vlm_actions = torch.as_tensor(self.rehearsal_vlm_actions[rehearsal_idxs]).to(self.device)
            rehearsal_rewards = torch.as_tensor(self.rehearsal_rewards[rehearsal_idxs]).to(self.device)
            rehearsal_not_dones = torch.as_tensor(self.rehearsal_not_dones[rehearsal_idxs]).to(self.device)
            rehearsal_task_id = torch.as_tensor(self.rehearsal_task_id[rehearsal_idxs]).to(self.device)
            rehearsal_similarity = torch.as_tensor(self.rehearsal_similarity[rehearsal_idxs]).to(self.device)
        else:
            rehearsal_obs = None

        # Sample from the standard buffer
        standard_idxs = self._get_idxs(standard_sample_count)
        standard_obs = self.obses[standard_idxs]
        standard_next_obs = self.next_obses[standard_idxs]
        if aug_funcs:
            for aug, func in aug_funcs.items():
                # apply crop and cutout first
                if 'crop' in aug or 'cutout' in aug:
                    standard_obs = func(standard_obs)
                    standard_next_obs = func(standard_next_obs)
                elif 'translate' in aug:
                    # pre_image_size must be smaller than image_size
                    og_obses = center_crop_images(standard_obs, self.pre_image_size)
                    og_next_obses = center_crop_images(standard_next_obs, self.pre_image_size)
                    standard_obs, rndm_idxs = func(og_obses, self.image_size, return_random_idxs=True)
                    standard_next_obs = func(og_next_obses, self.image_size, **rndm_idxs)

        standard_obs = torch.as_tensor(standard_obs, device=self.device).float()
        standard_next_obs = torch.as_tensor(standard_next_obs, device=self.device).float()
        standard_actions = torch.as_tensor(self.actions[standard_idxs]).to(self.device)
        standard_vlm_actions = torch.as_tensor(self.vlm_actions[standard_idxs]).to(self.device)
        standard_rewards = torch.as_tensor(self.rewards[standard_idxs]).to(self.device)
        standard_not_dones = torch.as_tensor(self.not_dones[standard_idxs]).to(self.device)
        standard_task_id = torch.as_tensor(self.task_id[standard_idxs]).to(self.device)
        standard_similarity = torch.as_tensor(self.similarity[standard_idxs]).to(self.device)

        # Combine the data
        if rehearsal_obs is not None:
            obs = torch.cat((rehearsal_obs, standard_obs), dim=0)
            next_obs = torch.cat((rehearsal_next_obs, standard_next_obs), dim=0)
            actions = torch.cat((rehearsal_actions, standard_actions), dim=0)
            vlm_actions = torch.cat((rehearsal_vlm_actions, standard_vlm_actions), dim=0)
            rewards = torch.cat((rehearsal_rewards, standard_rewards), dim=0)
            not_dones = torch.cat((rehearsal_not_dones, standard_not_dones), dim=0)
            task_id = torch.cat((rehearsal_task_id, standard_task_id), dim=0)
            similarity = torch.cat((rehearsal_similarity, standard_similarity), dim=0)
        else:
            obs = standard_obs
            next_obs = standard_next_obs
            actions = standard_actions
            vlm_actions = standard_vlm_actions
            rewards = standard_rewards
            not_dones = standard_not_dones
            task_id = standard_task_id
            similarity = standard_similarity

        return obs, actions, vlm_actions, rewards, next_obs, not_dones, task_id, similarity

    def sample_with_rehearsal_crop(self, n=None, L=None, step=0, current_task_name="",
                                   rehearsal_sample_ratio=0.3):
        if n is None:
            n = self.batch_size
        L.log('train/{}/rehearsal_sample_ratio'.format(current_task_name), rehearsal_sample_ratio, step)
        # For a new task
        # if task_index > 0:
        #     self.if_rehearsal_ratio_is_last = rehearsal_sample_ratio

        # Determine how many records to sample from the rehearsal buffer
        # Determine how many records to sample from the rehearsal buffer
        rehearsal_sample_count = int(n * rehearsal_sample_ratio)
        standard_sample_count = n

        # Sample from the rehearsal buffer
        # Compute the available sample count
        rehearsal_capacity_available = self.rehearsal_capacity if self.rehearsal_full else self.rehearsal_idx
        # print(f"------------rehearsal_len: {rehearsal_capacity_available}")
        L.log('train/{}/rehearsal_len'.format(current_task_name), rehearsal_capacity_available, step)

        # Wait until the buffer is full before using it
        if self.should_use_rehearsal and rehearsal_sample_count > 0 and rehearsal_capacity_available > 0:
            # Cap the sample count at the available size
            rehearsal_sample_count = min(int(n * rehearsal_sample_ratio), rehearsal_capacity_available)
            standard_sample_count = n - rehearsal_sample_count

            if rehearsal_sample_count > 0:
                # Sample only when high = rehearsal_capacity_available > 0
                rehearsal_idxs = np.random.randint(
                    0, rehearsal_capacity_available,
                    size=rehearsal_sample_count
                )
                rehearsal_obs = torch.as_tensor(self.rehearsal_env_obses[rehearsal_idxs], device=self.device).float()
                rehearsal_next_obs = torch.as_tensor(self.rehearsal_next_env_obses[rehearsal_idxs],
                                                     device=self.device).float()
                rehearsal_actions = torch.as_tensor(self.rehearsal_actions[rehearsal_idxs]).to(self.device)
                rehearsal_vlm_actions = torch.as_tensor(self.rehearsal_vlm_actions[rehearsal_idxs]).to(self.device)
                rehearsal_rewards = torch.as_tensor(self.rehearsal_rewards[rehearsal_idxs]).to(self.device)
                rehearsal_not_dones = torch.as_tensor(self.rehearsal_not_dones[rehearsal_idxs]).to(self.device)
                rehearsal_task_id = torch.as_tensor(self.rehearsal_task_id[rehearsal_idxs]).to(self.device)
                rehearsal_similarity = torch.as_tensor(self.rehearsal_similarity[rehearsal_idxs]).to(self.device)
            else:
                rehearsal_obs = None
        else:
            rehearsal_obs = None

        # Sample from the standard buffer
        standard_idxs = self._get_idxs(standard_sample_count)
        standard_obs = torch.as_tensor(self.obses[standard_idxs], device=self.device).float()
        standard_next_obs = torch.as_tensor(self.next_obses[standard_idxs], device=self.device).float()
        standard_actions = torch.as_tensor(self.actions[standard_idxs]).to(self.device)
        standard_vlm_actions = torch.as_tensor(self.vlm_actions[standard_idxs]).to(self.device)
        standard_rewards = torch.as_tensor(self.rewards[standard_idxs]).to(self.device)
        standard_not_dones = torch.as_tensor(self.not_dones[standard_idxs]).to(self.device)
        standard_task_id = torch.as_tensor(self.task_id[standard_idxs]).to(self.device)
        standard_similarity = torch.as_tensor(self.similarity[standard_idxs]).to(self.device)

        # Combine the data
        if rehearsal_obs is not None:
            obs = torch.cat((rehearsal_obs, standard_obs), dim=0)
            next_obs = torch.cat((rehearsal_next_obs, standard_next_obs), dim=0)
            actions = torch.cat((rehearsal_actions, standard_actions), dim=0)
            vlm_actions = torch.cat((rehearsal_vlm_actions, standard_vlm_actions), dim=0)
            rewards = torch.cat((rehearsal_rewards, standard_rewards), dim=0)
            not_dones = torch.cat((rehearsal_not_dones, standard_not_dones), dim=0)
            task_id = torch.cat((rehearsal_task_id, standard_task_id), dim=0)
            similarity = torch.cat((rehearsal_similarity, standard_similarity), dim=0)
        else:
            obs = standard_obs
            next_obs = standard_next_obs
            actions = standard_actions
            vlm_actions = standard_vlm_actions
            rewards = standard_rewards
            not_dones = standard_not_dones
            task_id = standard_task_id
            similarity = standard_similarity

        obs = augmentations.random_crop(obs)
        next_obs = augmentations.random_crop(next_obs)

        return obs, actions, vlm_actions, rewards, next_obs, not_dones, task_id, similarity

    def sample_with_rehearsal_translate(self, n=None, L=None, step=0, current_task_name="",
                                   rehearsal_sample_ratio=0.3):
        if n is None:
            n = self.batch_size
        L.log('train/{}/rehearsal_sample_ratio'.format(current_task_name), rehearsal_sample_ratio, step)
        # For a new task
        # if task_index > 0:
        #     self.if_rehearsal_ratio_is_last = rehearsal_sample_ratio

        # Determine how many records to sample from the rehearsal buffer
        # Determine how many records to sample from the rehearsal buffer
        rehearsal_sample_count = int(n * rehearsal_sample_ratio)
        standard_sample_count = n

        # Sample from the rehearsal buffer
        # Compute the available sample count
        rehearsal_capacity_available = self.rehearsal_capacity if self.rehearsal_full else self.rehearsal_idx
        # print(f"------------rehearsal_len: {rehearsal_capacity_available}")
        L.log('train/{}/rehearsal_len'.format(current_task_name), rehearsal_capacity_available, step)

        # Wait until the buffer is full before using it
        if self.should_use_rehearsal and rehearsal_sample_count > 0 and rehearsal_capacity_available > 0:
            # Cap the sample count at the available size
            rehearsal_sample_count = min(int(n * rehearsal_sample_ratio), rehearsal_capacity_available)
            standard_sample_count = n - rehearsal_sample_count

            if rehearsal_sample_count > 0:
                # Sample only when high = rehearsal_capacity_available > 0
                rehearsal_idxs = np.random.randint(
                    0, rehearsal_capacity_available,
                    size=rehearsal_sample_count
                )
                rehearsal_obs = torch.as_tensor(self.rehearsal_env_obses[rehearsal_idxs], device=self.device).float()
                rehearsal_next_obs = torch.as_tensor(self.rehearsal_next_env_obses[rehearsal_idxs],
                                                     device=self.device).float()
                rehearsal_actions = torch.as_tensor(self.rehearsal_actions[rehearsal_idxs]).to(self.device)
                rehearsal_vlm_actions = torch.as_tensor(self.rehearsal_vlm_actions[rehearsal_idxs]).to(self.device)
                rehearsal_rewards = torch.as_tensor(self.rehearsal_rewards[rehearsal_idxs]).to(self.device)
                rehearsal_not_dones = torch.as_tensor(self.rehearsal_not_dones[rehearsal_idxs]).to(self.device)
                rehearsal_task_id = torch.as_tensor(self.rehearsal_task_id[rehearsal_idxs]).to(self.device)
                rehearsal_similarity = torch.as_tensor(self.rehearsal_similarity[rehearsal_idxs]).to(self.device)
            else:
                rehearsal_obs = None
        else:
            rehearsal_obs = None

        # Sample from the standard buffer
        standard_idxs = self._get_idxs(standard_sample_count)
        standard_obs = torch.as_tensor(self.obses[standard_idxs], device=self.device).float()
        standard_next_obs = torch.as_tensor(self.next_obses[standard_idxs], device=self.device).float()
        standard_actions = torch.as_tensor(self.actions[standard_idxs]).to(self.device)
        standard_vlm_actions = torch.as_tensor(self.vlm_actions[standard_idxs]).to(self.device)
        standard_rewards = torch.as_tensor(self.rewards[standard_idxs]).to(self.device)
        standard_not_dones = torch.as_tensor(self.not_dones[standard_idxs]).to(self.device)
        standard_task_id = torch.as_tensor(self.task_id[standard_idxs]).to(self.device)
        standard_similarity = torch.as_tensor(self.similarity[standard_idxs]).to(self.device)

        # Combine the data
        if rehearsal_obs is not None:
            obs = torch.cat((rehearsal_obs, standard_obs), dim=0)
            next_obs = torch.cat((rehearsal_next_obs, standard_next_obs), dim=0)
            actions = torch.cat((rehearsal_actions, standard_actions), dim=0)
            vlm_actions = torch.cat((rehearsal_vlm_actions, standard_vlm_actions), dim=0)
            rewards = torch.cat((rehearsal_rewards, standard_rewards), dim=0)
            not_dones = torch.cat((rehearsal_not_dones, standard_not_dones), dim=0)
            task_id = torch.cat((rehearsal_task_id, standard_task_id), dim=0)
            similarity = torch.cat((rehearsal_similarity, standard_similarity), dim=0)
        else:
            obs = standard_obs
            next_obs = standard_next_obs
            actions = standard_actions
            vlm_actions = standard_vlm_actions
            rewards = standard_rewards
            not_dones = standard_not_dones
            task_id = standard_task_id
            similarity = standard_similarity

        obs = augmentations.random_translate(obs)
        next_obs = augmentations.random_translate(next_obs)

        return obs, actions, vlm_actions, rewards, next_obs, not_dones, task_id, similarity

    def sample_with_rehearsal_no_aug(self, aug_funcs=None, n=None, L=None, step=0, current_task_name="",
                                     rehearsal_sample_ratio=0.3, force_rehearsal_only=False,
                                     log_rehearsal_ratio=True):
        if n is None:
            n = self.batch_size
        if log_rehearsal_ratio:
            L.log('train/{}/rehearsal_sample_ratio'.format(current_task_name), rehearsal_sample_ratio, step)
        # For a new task
        # if task_index > 0:
        #     self.if_rehearsal_ratio_is_last = rehearsal_sample_ratio

        # Determine how many records to sample from the rehearsal buffer
        # Determine how many records to sample from the rehearsal buffer
        rehearsal_sample_count = int(n * rehearsal_sample_ratio)
        standard_sample_count = n

        # Sample from the rehearsal buffer
        # Compute the available sample count
        rehearsal_capacity_available = self.rehearsal_capacity if self.rehearsal_full else self.rehearsal_idx
        # print(f"------------rehearsal_len: {rehearsal_capacity_available}")
        if log_rehearsal_ratio:
            L.log('train/{}/rehearsal_len'.format(current_task_name), rehearsal_capacity_available, step)

        # Wait until the buffer is full before using it
        if force_rehearsal_only and rehearsal_capacity_available <= 0:
            raise RuntimeError(
                "source-only replay requires at least one retrieved source transition"
            )

        if self.should_use_rehearsal and rehearsal_sample_count > 0 and rehearsal_capacity_available > 0:
            # Cap the sample count at the available size
            if force_rehearsal_only:
                # Sampling is with replacement, so a full source batch can be
                # formed even before the rehearsal buffer contains n entries.
                rehearsal_sample_count = n
            elif getattr(self, 'sample_rehearsal_with_replacement', False):
                rehearsal_sample_count = int(n * rehearsal_sample_ratio)
            else:
                rehearsal_sample_count = min(int(n * rehearsal_sample_ratio), rehearsal_capacity_available)
            standard_sample_count = n - rehearsal_sample_count

            if rehearsal_sample_count > 0:
                # Sample only when high = rehearsal_capacity_available > 0
                rehearsal_idxs = np.random.randint(
                    0, rehearsal_capacity_available,
                    size=rehearsal_sample_count
                )
                rehearsal_obs = torch.as_tensor(self.rehearsal_env_obses[rehearsal_idxs], device=self.device).float()
                rehearsal_next_obs = torch.as_tensor(self.rehearsal_next_env_obses[rehearsal_idxs],
                                                     device=self.device).float()
                rehearsal_actions = torch.as_tensor(self.rehearsal_actions[rehearsal_idxs]).to(self.device)
                rehearsal_vlm_actions = torch.as_tensor(self.rehearsal_vlm_actions[rehearsal_idxs]).to(self.device)
                rehearsal_rewards = torch.as_tensor(self.rehearsal_rewards[rehearsal_idxs]).to(self.device)
                rehearsal_not_dones = torch.as_tensor(self.rehearsal_not_dones[rehearsal_idxs]).to(self.device)
                rehearsal_task_id = torch.as_tensor(self.rehearsal_task_id[rehearsal_idxs]).to(self.device)
                rehearsal_similarity = torch.as_tensor(self.rehearsal_similarity[rehearsal_idxs]).to(self.device)
            else:
                rehearsal_obs = None
        else:
            rehearsal_obs = None

        # Sample from the standard buffer
        standard_idxs = self._get_idxs(standard_sample_count)
        standard_obs = torch.as_tensor(self.obses[standard_idxs], device=self.device).float()
        standard_next_obs = torch.as_tensor(self.next_obses[standard_idxs], device=self.device).float()
        standard_actions = torch.as_tensor(self.actions[standard_idxs]).to(self.device)
        standard_vlm_actions = torch.as_tensor(self.vlm_actions[standard_idxs]).to(self.device)
        standard_rewards = torch.as_tensor(self.rewards[standard_idxs]).to(self.device)
        standard_not_dones = torch.as_tensor(self.not_dones[standard_idxs]).to(self.device)
        standard_task_id = torch.as_tensor(self.task_id[standard_idxs]).to(self.device)
        standard_similarity = torch.as_tensor(self.similarity[standard_idxs]).to(self.device)

        # Combine the data
        if rehearsal_obs is not None:
            obs = torch.cat((rehearsal_obs, standard_obs), dim=0)
            next_obs = torch.cat((rehearsal_next_obs, standard_next_obs), dim=0)
            actions = torch.cat((rehearsal_actions, standard_actions), dim=0)
            vlm_actions = torch.cat((rehearsal_vlm_actions, standard_vlm_actions), dim=0)
            rewards = torch.cat((rehearsal_rewards, standard_rewards), dim=0)
            not_dones = torch.cat((rehearsal_not_dones, standard_not_dones), dim=0)
            task_id = torch.cat((rehearsal_task_id, standard_task_id), dim=0)
            similarity = torch.cat((rehearsal_similarity, standard_similarity), dim=0)
        else:
            obs = standard_obs
            next_obs = standard_next_obs
            actions = standard_actions
            vlm_actions = standard_vlm_actions
            rewards = standard_rewards
            not_dones = standard_not_dones
            task_id = standard_task_id
            similarity = standard_similarity

        return obs, actions, vlm_actions, rewards, next_obs, not_dones, task_id, similarity

    def sample_rad(self, n=None):
        obs, actions, vlm_actions, rewards, next_obs, not_dones, task_id, similarity = self.__sample__(n=n)

        # walker
        obs = augmentations.random_crop(obs)
        next_obs = augmentations.random_crop(next_obs)

        # thers
        # obs = augmentations.random_translate(obs)
        # next_obs = augmentations.random_translate(next_obs)

        # on used
        # obs = augmentations.random_shift(obs, pad)
        # next_obs = augmentations.random_shift(next_obs, pad)
        return obs, actions, vlm_actions, rewards, next_obs, not_dones, task_id, similarity

    def sample_raddeepmdp(self, aug_funcs, n=None):
        size = self.capacity if self.full else self.idx
        if size <= 0:
            raise ValueError('Cannot sample from an empty replay buffer.')
        sample_count = self.batch_size if n is None else n
        idxs = np.random.randint(0, size, size=sample_count)

        return self._sample_raddeepmdp_indices(idxs, aug_funcs)

    def sample_task_raddeepmdp(self, task_id, aug_funcs, n=None):
        """Sample a full batch from one task in the standard replay buffer.

        This is used by target-only critic training. Sampling is with
        replacement, matching the existing replay sampling behaviour and
        preserving the configured batch size even when few target samples are
        available.
        """
        size = self.capacity if self.full else self.idx
        if size <= 0:
            raise ValueError('Cannot sample from an empty replay buffer.')

        task_id = int(task_id)
        valid_task_ids = self.task_id[:size].reshape(-1)
        candidate_idxs = np.flatnonzero(valid_task_ids == task_id)
        if candidate_idxs.size == 0:
            available_ids, counts = np.unique(valid_task_ids, return_counts=True)
            available = {int(k): int(v) for k, v in zip(available_ids, counts)}
            raise ValueError(
                f'No transitions for task_id={task_id} in the standard replay buffer; '
                f'available_task_counts={available}'
            )

        sample_count = self.batch_size if n is None else n
        idxs = np.random.choice(candidate_idxs, size=sample_count, replace=True)
        return self._sample_raddeepmdp_indices(idxs, aug_funcs)

    def _sample_raddeepmdp_indices(self, idxs, aug_funcs):
        """Materialize and augment a preselected set of replay indices."""

        obses = self.obses[idxs]
        next_obses = self.next_obses[idxs]

        if aug_funcs:
            for aug, func in aug_funcs.items():
                # apply crop and cutout first
                if 'crop' in aug or 'cutout' in aug:
                    obses = func(obses)
                    next_obses = func(next_obses)
                elif 'translate' in aug:
                    og_obses = center_crop_images(obses, self.pre_image_size)
                    og_next_obses = center_crop_images(next_obses, self.pre_image_size)
                    obses, rndm_idxs = func(og_obses, self.image_size, return_random_idxs=True)
                    next_obses = func(og_next_obses, self.image_size, **rndm_idxs)

        obs = torch.as_tensor(obses, device=self.device).float()
        next_obs = torch.as_tensor(next_obses, device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs]).to(self.device)
        vlm_actions = torch.as_tensor(self.vlm_actions[idxs]).to(self.device)
        rewards = torch.as_tensor(self.rewards[idxs]).to(self.device)
        not_dones = torch.as_tensor(self.not_dones[idxs]).to(self.device)
        task_id = torch.as_tensor(self.task_id[idxs]).to(self.device)
        similarity = torch.as_tensor(self.similarity[idxs]).to(self.device)

        return obs, actions, vlm_actions, rewards, next_obs, not_dones, task_id, similarity

    def filter_top_experience(self, VLM_agent, RL_agent, L, step, seed, quantile=90, data_per_task=500, res_dir="",
                              ft_count=0, cur_task_name="", Loss_type="", warnming_up=0):
        # Validate data integrity
        if len(self.returns_ft) == 0:
            print("Warning: No returns data available!")
            return False

        self._align_ft_data_lengths("filter_top_experience")

        # Validate data integrity
        if len(self.returns_ft) == 0:
            print("Warning: No returns data available!")
            return False

        if len(self.returns_ft) != len(self.task_name_ft):
            print(
                f"Warning: Data length mismatch! returns: {len(self.returns_ft)}, task_names: {len(self.task_name_ft)}")
            return False

        # Group records by task
        task_data = {}
        for i in range(len(self.task_name_ft)):
            task_name = self.task_name_ft[i]
            if task_name not in task_data:
                task_data[task_name] = {
                    'indices': [],
                    'returns': [],
                    'rewards': [],
                    'vlm_obses': [],
                    # 'vlm_feat': [],
                    'rl_actions': []
                }

            task_data[task_name]['indices'].append(i)
            task_data[task_name]['returns'].append(self.returns_ft[i])
            task_data[task_name]['rewards'].append(self.rewards_ft[i])
            task_data[task_name]['vlm_obses'].append(self.vlm_obses_ft[i])
            task_data[task_name]['rl_actions'].append(self.rl_actions_ft[i])

        print(f"数据分组完成，共 {len(task_data)} 个任务")

        # Filter and sample each task separately
        all_final_indices = []
        task_final_counts = {}  # Track final sample counts per task

        for task_name, data in task_data.items():
            if len(data['returns']) == 0:
                continue

            task_returns = np.array(data['returns'])

            # Compute the task-specific quantile threshold
            if len(task_returns) > 1:
                threshold = np.percentile(task_returns, quantile)
            else:
                threshold = task_returns[0]

            # Keep returns at or above the task threshold
            task_top_indices = []
            paired_len = min(len(task_returns), len(data['indices']))
            for idx_in_buffer, ret in zip(data['indices'][:paired_len], task_returns[:paired_len]):
                if ret >= threshold:
                    task_top_indices.append(idx_in_buffer)

            # Balance tasks when sampling filtered data
            if data_per_task is not None and len(task_top_indices) > data_per_task:
                task_seed = seed + zlib.crc32(str(task_name).encode("utf-8")) % 10000
                rng = np.random.default_rng(task_seed)
                sampled_indices = rng.choice(task_top_indices, size=data_per_task, replace=False)
                task_final_indices = sampled_indices.tolist()
            else:
                task_final_indices = task_top_indices

            all_final_indices.extend(task_final_indices)

            # Record final sample counts by task
            task_final_counts[task_name] = len(task_final_indices)
            # print(
            #     f"Task '{task_name}': {len(data['returns'])} original -> {len(task_top_indices)} filtered -> {len(task_final_indices)} sampled")

        # Write final sample counts to a text log
        if res_dir:
            os.makedirs(res_dir, exist_ok=True)

            # log_file = os.path.join(res_dir, f"task_{cur_task_name}_final_counts_step{step}_ft{ft_count}.txt")
            # with open(log_file, 'w', encoding='utf-8') as f:
            #     # Write the header
            #     f.write(f"Final sample counts by task\n")
            #     f.write(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            #     f.write(f"Filter quantile: {quantile}%\n")
            #     f.write(f"Maximum samples per task: {data_per_task}\n")
            #     f.write("=" * 40 + "\n\n")

            #     # Write in task name order
            #     sorted_tasks = sorted(task_final_counts.keys())
            #     for task_name in sorted_tasks:
            #         count = task_final_counts[task_name]
            #         f.write(f"{task_name}: {count} records\n")

            #     # Write totals
            #     total_count = sum(task_final_counts.values())
            #     f.write(f"\n Total: {total_count} records across {len(task_final_counts)} tasks\n")

            #     # print(f"Task sample counts saved to: {log_file}")

        # Print a summary to the console
        total_final_count = len(all_final_indices)
        print(f"\n总计: {total_final_count} 条数据来自 {len(task_final_counts)} 个任务")

        if total_final_count == 0:
            print("Warning: 没有数据通过筛选!")
            return False

        self.all_final_indices = all_final_indices
        # Save filtered data for VLM fine-tuning
        if Loss_type != "value" and Loss_type != "expert":
            saved_count = 0
            for i in all_final_indices:
                VLM_agent.save_fine_tuning_data(
                    np.array(self.vlm_obses_ft[i]),
                    self.task_name_ft[i],
                    self.rl_actions_ft[i],
                    self.rewards_ft[i],
                    seed,
                    ego_state=self.vlm_ego_ft[i] if i < len(self.vlm_ego_ft) else None
                )
                saved_count += 1

            print(f"成功保存 {saved_count}/{total_final_count} 条数据用于VLM微调")
        else:
            pass

        return True

    @torch.no_grad()
    def _compute_action_advantage_scores(self, RL_agent, task_name, observations, actions,
                                         batch_size=256):
        """Estimate Q(s,a)-Q(s,mu(s)) for timestep-level target filtering."""
        if RL_agent is None or not hasattr(RL_agent, "critic") or not hasattr(RL_agent, "actor"):
            raise ValueError("Advantage filtering requires an RL agent with actor and critic.")

        n_samples = len(observations)
        if n_samples == 0:
            return np.empty(0, dtype=np.float32)

        device = getattr(RL_agent, "device", self.device)
        task_id = self.env_name2id[task_name]
        scores = []
        actor_training = RL_agent.actor.training
        critic_training = RL_agent.critic.training
        RL_agent.actor.eval()
        RL_agent.critic.eval()
        try:
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                obs_batch = torch.as_tensor(
                    np.asarray(observations[start:end]), device=device
                ).float()
                action_batch = torch.as_tensor(
                    np.asarray(actions[start:end]), device=device
                ).float()
                task_batch = torch.full(
                    (end - start, 1), int(task_id), dtype=torch.long, device=device
                )

                q1_action, q2_action = RL_agent.critic(
                    obs_batch, action_batch, task_batch, detach_encoder=True
                )
                q_action = torch.min(q1_action, q2_action).squeeze(-1)

                policy_action, _, _, _ = RL_agent.actor(
                    obs_batch,
                    task_batch,
                    compute_pi=False,
                    compute_log_pi=False,
                    detach_encoder=True,
                )
                q1_policy, q2_policy = RL_agent.critic(
                    obs_batch, policy_action, task_batch, detach_encoder=True
                )
                q_policy = torch.min(q1_policy, q2_policy).squeeze(-1)
                scores.append((q_action - q_policy).detach().cpu().numpy())
        finally:
            RL_agent.actor.train(actor_training)
            RL_agent.critic.train(critic_training)

        return np.concatenate(scores, axis=0).astype(np.float32, copy=False)

    @torch.no_grad()
    def _compute_action_q_scores(self, RL_agent, task_name, observations, actions,
                                 batch_size=256):
        """Estimate the conservative Q-value of each stored RL action."""
        if RL_agent is None or not hasattr(RL_agent, "critic"):
            raise ValueError("Q-value filtering requires an RL agent with a critic.")

        n_samples = len(observations)
        if n_samples == 0:
            return np.empty(0, dtype=np.float32)

        device = getattr(RL_agent, "device", self.device)
        task_id = self.env_name2id[task_name]
        scores = []
        critic_training = RL_agent.critic.training
        RL_agent.critic.eval()
        try:
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                obs_batch = torch.as_tensor(
                    np.asarray(observations[start:end]), device=device
                ).float()
                action_batch = torch.as_tensor(
                    np.asarray(actions[start:end]), device=device
                ).float()
                task_batch = torch.full(
                    (end - start, 1), int(task_id), dtype=torch.long, device=device
                )
                q1_action, q2_action = RL_agent.critic(
                    obs_batch, action_batch, task_batch, detach_encoder=True
                )
                q_action = torch.min(q1_action, q2_action).squeeze(-1)
                scores.append(q_action.detach().cpu().numpy())
        finally:
            RL_agent.critic.train(critic_training)

        return np.concatenate(scores, axis=0).astype(np.float32, copy=False)

    def filter_experience(self, VLM_agent, RL_agent, L, step, seed,
                          quantile=90,
                          current_task_ratio=0.8,
                          data_per_task=500,
                          res_dir="", ft_count=0, cur_task_name="",
                          Loss_type="", warning_up=0,
                          mode = "top90",  # "top90" or "cached_proportional"
                          selection_strategy="top5", entropy=None,
                          exact_quantile_count=False,

    ):
        profile_started_at = time.perf_counter()
        supported_strategies = {
            "top5", "eddf",
            "rtg_top1", "rtg_top5", "rtg_top10",
            "qvalue_top5", "advantage_top5", "random_top5",
        }
        if selection_strategy not in supported_strategies:
            raise ValueError(f"Unsupported FT selection strategy: {selection_strategy}")
        if selection_strategy == "eddf" and (entropy is None or not np.isfinite(entropy)):
            raise ValueError("EDDF requires a finite target-policy entropy")
        """
        Filter experiences for VLM fine-tuning in one of two modes:
        - top90: Keep the top 90% by return and store original buffer indices in self.all_final_indices.
        - cached_proportional: Top90 -> cache in VLMBatchSampler -> sample proportionally. Use self._memory_samples with self.all_final_indices set to None.
        """

        # ========== 1. Align and clean data ==========
        if len(self.returns_ft) == 0:
            print("Warning: No returns data available!")
            return False

        self._align_ft_data_lengths("filter_experience")

        if len(self.returns_ft) != len(self.task_name_ft):
            print(f"Warning: Data length mismatch!")
            return False

        # ========== 2. Group by task and retain the top 90% ==========
        task_data = {}
        for i in range(len(self.task_name_ft)):
            task_name = self.task_name_ft[i]
            if task_name not in task_data:
                task_data[task_name] = {
                    'indices': [],
                    'returns': [],
                    'vlm_obses': [],
                    'obses': [],
                    'next_obses': [],
                    'rl_actions': [],
                    'vlm_actions': [],
                    'rewards': [],
                    'not_dones': []
                }

            task_data[task_name]['indices'].append(i)
            task_data[task_name]['returns'].append(self.returns_ft[i])
            task_data[task_name]['vlm_obses'].append(self.vlm_obses_ft[i])
            task_data[task_name]['obses'].append(self.obses_ft[i])
            task_data[task_name]['next_obses'].append(self.next_obses_ft[i])
            task_data[task_name]['rl_actions'].append(self.rl_actions_ft[i])
            task_data[task_name]['vlm_actions'].append(self.vlm_actions_ft[i])
            task_data[task_name]['rewards'].append(self.rewards_ft[i])
            task_data[task_name]['not_dones'].append(self.not_done_ft[i])

        print(f"数据分组完成，共 {len(task_data)} 个任务，模式: {mode}")

        # ========== 3. Filter individual time steps ==========
        top90_indices_by_task = {}

        for task_name, data in task_data.items():
            if len(data['returns']) == 0:
                continue

            task_returns = np.array(data['returns'])
            if selection_strategy in {"qvalue_top5", "advantage_top5", "random_top5"}:
                if selection_strategy == "qvalue_top5":
                    selection_scores = self._compute_action_q_scores(
                        RL_agent,
                        task_name,
                        data['obses'],
                        data['rl_actions'],
                    )
                elif selection_strategy == "advantage_top5":
                    selection_scores = self._compute_action_advantage_scores(
                        RL_agent,
                        task_name,
                        data['obses'],
                        data['rl_actions'],
                    )
                else:
                    task_seed = seed + zlib.crc32(
                        f"{task_name}:random_top5".encode("utf-8")
                    ) % 10000
                    rng = np.random.default_rng(task_seed)
                    selection_scores = rng.random(len(task_returns)).astype(np.float32)
                if selection_strategy == "qvalue_top5":
                    score_name = "qvalue"
                elif selection_strategy == "advantage_top5":
                    score_name = "advantage"
                else:
                    score_name = "random_score"
            else:
                selection_scores = task_returns
                score_name = "return_to_go"

            if selection_strategy == "eddf":
                # Equivalent to median(z) + alpha * IQR(z) for a positive
                # median/MAD scaling of returns, including the zero-MAD case.
                normalized_entropy = (entropy + 1.0) / 2.0
                alpha = 1.0 / (1.0 + np.exp(5.0 * (normalized_entropy - 0.5)))
                q25, q75 = np.percentile(task_returns, [25, 75])
                threshold = np.median(task_returns) + alpha * (q75 - q25)
                L.log('train_ft/eddf_entropy', entropy, step)
                L.log('train_ft/eddf_alpha', alpha, step)
            else:
                if selection_strategy in {"rtg_top1"}:
                    effective_quantile = 99
                elif selection_strategy in {"rtg_top10"}:
                    effective_quantile = 90
                else:
                    effective_quantile = quantile
                threshold = (
                    np.percentile(selection_scores, effective_quantile)
                    if len(selection_scores) > 1 else selection_scores[0]
                )

            paired_len = min(len(selection_scores), len(data['indices']))
            if exact_quantile_count and selection_strategy != "eddf":
                # Select an exact percentage per task. For example, 10,000
                # samples with quantile=95/90 produce exactly 500/1,000
                # samples. Stable sorting resolves boundary ties without
                # allowing the selected count to grow unexpectedly.
                keep_count = max(
                    1,
                    int(np.ceil(paired_len * (100.0 - effective_quantile) / 100.0)),
                )
                ranked_local_indices = np.argsort(
                    -np.asarray(selection_scores[:paired_len]), kind='stable'
                )[:keep_count]
                top_indices = [
                    {
                        'global_idx': data['indices'][local_idx],
                        'local_idx': int(local_idx),
                        'return': task_returns[local_idx],
                        'selection_score': float(selection_scores[local_idx]),
                    }
                    for local_idx in ranked_local_indices
                ]
                print(
                    f"[exact source selection] task={task_name}, raw={paired_len}, "
                    f"top_percent={100.0 - effective_quantile:g}%, selected={len(top_indices)}"
                )
            else:
                top_indices = []
                for local_idx, (idx_in_buffer, score) in enumerate(
                    zip(data['indices'][:paired_len], selection_scores[:paired_len])
                ):
                    if score >= threshold:
                        top_indices.append({
                            'global_idx': idx_in_buffer,
                            'local_idx': local_idx,
                            'return': task_returns[local_idx],
                            'selection_score': float(score),
                        })

            if selection_strategy == "eddf" and len(top_indices) <= 1 and len(task_returns) > 1:
                threshold = np.percentile(task_returns, quantile)
                top_indices = [
                    {'global_idx': idx, 'local_idx': i, 'return': ret}
                    for i, (idx, ret) in enumerate(zip(data['indices'][:paired_len], task_returns[:paired_len]))
                    if ret >= threshold
                ]
            if selection_strategy == "eddf":
                L.log('train_ft/eddf_threshold', threshold, step)
                L.log('train_ft/eddf_selected_before_cap', len(top_indices), step)
            if selection_strategy in {"qvalue_top5", "advantage_top5", "random_top5"}:
                L.log(f'train_ft/{score_name}_threshold', float(threshold), step)
                L.log(f'train_ft/{score_name}_selected_before_cap', len(top_indices), step)

            print("data_per_task:", type(data_per_task))
            print("data_per_task:", data_per_task)
            if data_per_task is not None and len(top_indices) > data_per_task:
                task_seed = seed + zlib.crc32(str(task_name).encode("utf-8")) % 10000
                rng = np.random.default_rng(task_seed)
                selected = rng.choice(len(top_indices), size=data_per_task, replace=False)
                top_indices = [top_indices[i] for i in selected]

            top90_indices_by_task[task_name] = top_indices

        total_top90 = sum(len(v) for v in top90_indices_by_task.values())
        print(f"[{selection_strategy}筛选] 总计 {total_top90} 条高质量数据")

        if exact_quantile_count:
            fine_agent = getattr(VLM_agent, 'fine_agent', None)
            if fine_agent is not None and hasattr(fine_agent, 'data_len'):
                # Source sample count is determined by the selected percentage,
                # so keep enough distinct image slots for the whole batch.
                fine_agent.data_len = max(1, total_top90)

        # Build a dictionary of top-90% counts for logging
        top90_counts = {task: len(indices) for task, indices in top90_indices_by_task.items()}
        total_top90 = sum(top90_counts.values())
        print(f"[{selection_strategy}筛选] 总计 {total_top90} 条高质量数据")

        # ========== 4. Handle the selected mode ==========
        if mode == "top90":
            all_final_indices = []
            for task_name, indices_info in top90_indices_by_task.items():
                all_final_indices.extend([info['global_idx'] for info in indices_info])

            rng = np.random.default_rng(seed)
            rng.shuffle(all_final_indices)
            self._save_fine_tuning_data(VLM_agent, all_final_indices, Loss_type, seed)

            # all_final_indices: For VLM fine-tuning
            self.all_final_indices = all_final_indices
            # memory_final_indices: Keep all quantile-filtered records for memory reconstruction
            self.memory_final_indices = all_final_indices.copy()
            if self.cost_profiler is not None:
                raw_counts = {task: len(data['returns']) for task, data in task_data.items()}
                self.cost_profiler.record_selection(raw_counts, top90_counts, top90_counts, step)
                self.cost_profiler.record_duration(
                    "experience_filter_and_sampling",
                    time.perf_counter() - profile_started_at,
                    items=len(all_final_indices),
                    details={"mode": mode, "raw_entries": sum(raw_counts.values())},
                )
            # Clear stale data
            if hasattr(self, '_memory_samples'):
                delattr(self, '_memory_samples')

            # Pass top90_counts, a count dictionary, instead of top90_indices_by_task, a dictionary of lists
            # self._log_statistics(res_dir, cur_task_name, step, ft_count, mode,
            #                      top90_counts=top90_counts)
            return True

        elif mode == "cached_proportional":
            # Top90 -> VLMBatchSampler -> Sample proportionally
            if self.vlm_buffer is None:
                raise ValueError("cached_proportional模式需要提供vlm_batch_sampler参数")

            print(f"\n[Cached Proportional] 缓存Top90数据到VLMBatchSampler...")

            # Optionally clear previous data
            # vlm_batch_sampler.task_buffers.clear()
            # vlm_batch_sampler.task_names.clear()

            added_counts = {}
            for task_name, indices_info in top90_indices_by_task.items():
                if len(indices_info) == 0:
                    continue

                # Ensure the task exists
                task_id = self.vlm_buffer.env_name2id[task_name]
                if task_id not in self.vlm_buffer.task_buffers:
                    self.vlm_buffer.add_task(task_name)

                added_count = 0
                for info in indices_info:
                    local_idx = info['local_idx']
                    data = task_data[task_name]

                    obs = data['obses'][local_idx]
                    vlm_obs = data['vlm_obses'][local_idx]
                    rl_action = data['rl_actions'][local_idx]
                    vlm_action = data['vlm_actions'][local_idx]
                    reward = data['rewards'][local_idx]
                    return_rl = data['returns'][local_idx]
                    next_obs = data['next_obses'][local_idx]
                    not_done = data['not_dones'][local_idx]
                    done = (not_done == 0.0)

                    self.vlm_buffer.add(
                        obs=obs,
                        vlm_obs=vlm_obs,
                        RL_action=rl_action,
                        VLM_action=vlm_action,
                        reward=reward,
                        return_rl=return_rl,
                        next_obs=next_obs,
                        done=done,
                        task_name=task_name
                    )
                    added_count += 1

                added_counts[task_name] = added_count

            print(f"[Cached] VLMBatchSampler缓存完成: {sum(added_counts.values())} 条")

            # Sample proportionally
            print(f"[Cached] 执行按比例采样 (current_ratio={current_task_ratio})...")
            n_samples = total_top90  # or int(total_top90 * 0.8)

            current_task_id = self.vlm_buffer.env_name2id[cur_task_name]
            if current_task_id not in self.vlm_buffer.task_buffers:
                self.vlm_buffer.add_task(cur_task_name)
                current_task_id = self.vlm_buffer.env_name2id[cur_task_name]
            self.vlm_buffer.current_task_id = current_task_id
            current_buffer = self.vlm_buffer.task_buffers[current_task_id]
            print(f"[Cached] current_task_id={current_task_id}, cur_task={cur_task_name}, "
                  f"buffer_size={current_buffer['size']}")

            training_samples = self.vlm_buffer.sample_weighted_for_vlm_finetune(
                n=n_samples,
                current_task_ratio=current_task_ratio
            )

            print(f"[Cached] 采样完成: {len(training_samples)} 条训练数据")

            # Save to VLM_agent
            saved_count = 0
            for sample in training_samples:
                if Loss_type not in ["value", "expert"]:
                    VLM_agent.save_fine_tuning_data(
                        np.array(sample['input']),
                        sample['task'],
                        sample['rl_action'],
                        sample['return'],
                        seed
                    )
                    saved_count += 1

            print(f"[Cached] 成功保存 {saved_count} 条数据")

            # Compute final sample counts
            final_counts = {}
            for sample in training_samples:
                task = sample['task']
                final_counts[task] = final_counts.get(task, 0) + 1

            # memory uses all quantile-filtered samples regardless of VLM sampling
            memory_final_indices = []
            for task_name, indices_info in top90_indices_by_task.items():
                memory_final_indices.extend([info['global_idx'] for info in indices_info])

            # Use the sampled subset only for VLM fine-tuning
            self._memory_samples = training_samples
            self.all_final_indices = None
            self.memory_final_indices = memory_final_indices
            if self.cost_profiler is not None:
                raw_counts = {task: len(data['returns']) for task, data in task_data.items()}
                self.cost_profiler.record_selection(raw_counts, top90_counts, final_counts, step)
                self.cost_profiler.record_duration(
                    "experience_filter_and_sampling",
                    time.perf_counter() - profile_started_at,
                    items=len(training_samples),
                    details={"mode": mode, "raw_entries": sum(raw_counts.values())},
                )

            # Pass both dictionaries
            # self._log_statistics(res_dir, cur_task_name, step, ft_count, mode,
            #                      top90_counts=added_counts,  # Dictionary
            #                      final_counts=final_counts)
            return True

        else:
            raise ValueError(f"Unknown mode: {mode}, use 'top90' or 'cached_proportional'")

    def _save_fine_tuning_data(self, VLM_agent, indices, Loss_type, seed):
        """Save data to VLM_agent."""
        if Loss_type in ["value", "expert"]:
            return 0

        saved_count = 0
        for idx in indices:
            VLM_agent.save_fine_tuning_data(
                np.array(self.vlm_obses_ft[idx]),
                self.task_name_ft[idx],
                self.rl_actions_ft[idx],
                self.rewards_ft[idx],
                seed,
                ego_state=self.vlm_ego_ft[idx] if idx < len(self.vlm_ego_ft) else None
            )
            saved_count += 1

        print(f"[Save] 成功保存 {saved_count} 条数据用于VLM微调")
        return saved_count

    def _log_statistics(self, res_dir, cur_task_name, step, ft_count, mode,
                        top90_counts=None, final_counts=None):
        """Log sampling statistics."""
        if not res_dir:
            return

        import os
        import datetime

        os.makedirs(res_dir, exist_ok=True)
        log_file = os.path.join(res_dir, f"task:{cur_task_name}_step{step}_ft{ft_count}_{mode}.txt")

        with open(log_file, 'w', encoding='utf-8') as f:
            f.write(f"经验筛选统计 (模式: {mode})\n")
            f.write(f"时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 50 + "\n\n")

            if top90_counts:
                f.write("[Top90筛选阶段]\n")
                # Ensure the input is a dictionary
                if isinstance(top90_counts, dict):
                    for task, count in sorted(top90_counts.items()):
                        f.write(f"  {task}: {count}条\n")
                    f.write(f"  Top90总计: {sum(top90_counts.values())}条\n\n")
                else:
                    f.write(f"  数据格式错误: {type(top90_counts)}\n\n")

            if final_counts:
                f.write("[最终采样阶段]\n")
                if isinstance(final_counts, dict):
                    for task, count in sorted(final_counts.items()):
                        f.write(f"  {task}: {count}条\n")
                    f.write(f"  最终总计: {sum(final_counts.values())}条\n")
                else:
                    f.write(f"  数据格式错误: {type(final_counts)}\n")

        print(f"[Log] 统计已保存: {log_file}")

    def _get_memory_rebuild_task_names(self):
        task_names = []
        if self.memory_final_indices is not None:
            for idx in self.memory_final_indices:
                if idx < len(self.task_name_ft):
                    task_names.append(self.task_name_ft[idx])
        return task_names

    def _reset_memory_for_rebuild(self, cur_task_name, current_task_only=False):
        unique_tasks = sorted(set(self._get_memory_rebuild_task_names()))
        if current_task_only:
            tasks_to_clear = [cur_task_name]
        else:
            tasks_to_clear = unique_tasks if unique_tasks else [cur_task_name]

        print(f"[memory-reset] clear task memory only: {tasks_to_clear}; keep other task memories")
        for task_name in tasks_to_clear:
            self.memory.clear_task_memory(task_name)

    def train_memory(self, step, L, cur_task_name, VLM_agent, current_task_only=False):
        profile_started_at = time.perf_counter()
        entries_before = len(self.memory) if hasattr(self, 'memory') else 0
        profile_items = 0
        if self.memory_final_indices is not None:
            profile_items = sum(
                1 for i in self.memory_final_indices
                if (not current_task_only) or self.task_name_ft[i] == cur_task_name
            )
        #
        self._reset_memory_for_rebuild(cur_task_name, current_task_only=current_task_only)

        # Each call follows a VLM update
        # if step >= 30000:  # warming up
        #     # self.memory.recompute_all_features(VLM_agent, cur_task_name)
        #     self.memory.clear()

        # memory reconstruction uses all original buffer indices retained by the quantile filter
        if self.memory_final_indices is not None:
            for i in self.memory_final_indices:
                sample_task_name = self.task_name_ft[i]
                if current_task_only and sample_task_name != cur_task_name:
                    continue
                vlm_obs_np = np.array(self.vlm_obses_ft[i])
                vis_feat, task_feat = VLM_agent.update_cached_features(vlm_obs_np, sample_task_name)
                if vis_feat.dim() == 2 and vis_feat.shape[0] == 1:
                    vis_feat = vis_feat.squeeze(0)

                self.memory.add_experience(
                    obs=torch.as_tensor(self.obses_ft[i], device=self.device).float(),
                    rl_action=torch.as_tensor(self.rl_actions_ft[i], device=self.device).float(),
                    vlm_action=torch.as_tensor(self.vlm_actions_ft[i], device=self.device).float(),
                    reward=self.rewards_ft[i],
                    next_obs=torch.as_tensor(self.next_obses_ft[i], device=self.device).float(),
                    not_dones=self.not_done_ft[i],
                    task_name=sample_task_name,
                    vis_feat=vis_feat,
                    task_feat=task_feat,
                    vlm_obs=vlm_obs_np
                )

            self.memory_count = self.memory_count + 1
            print(f"memory_count: {self.memory_count}; memory_len: {len(self.memory.memory['indices'])}")
            L.log('train/{}/memory_len'.format(cur_task_name), len(self.memory.memory['indices']), step)

        else:
            pass
        if self.cost_profiler is not None:
            profile_duration = time.perf_counter() - profile_started_at
            entries_by_task = dict(Counter(
                str(x) for x in self.memory.memory.get('task_names', [])
            ))
            self.cost_profiler.record_duration(
                "memory_build",
                profile_duration,
                items=profile_items,
                details={
                    "entries_before": entries_before,
                    "entries_after": len(self.memory),
                    "current_task_only": bool(current_task_only),
                    "task": cur_task_name,
                },
            )
            self.cost_profiler.record_memory_growth(
                operation="memory_build",
                step=step,
                task=cur_task_name,
                duration_s=profile_duration,
                entries_before=entries_before,
                entries_after=len(self.memory),
                candidate_entries=profile_items,
                entries_by_task=entries_by_task,
                memory_object=self.memory,
            )

    def refresh_memory_features(self, VLM_agent, task_names=None):
        if not self.should_use_rehearsal or not hasattr(self, 'memory') or len(self.memory) == 0:
            return 0

        profile_started_at = time.perf_counter()
        task_name_filter = None if task_names is None else set(task_names)
        refreshed = 0
        memory_task_names = self.memory.memory.get('task_names', [])
        memory_vlm_obses = self.memory.memory.get('vlm_obses', [])

        for idx, task_name in enumerate(memory_task_names):
            if task_name_filter is not None and task_name not in task_name_filter:
                continue
            if idx >= len(memory_vlm_obses):
                continue

            vlm_obs = memory_vlm_obses[idx]
            if vlm_obs is None:
                continue

            vis_feat, task_feat = VLM_agent.update_cached_features(np.array(vlm_obs), task_name)
            if torch.is_tensor(vis_feat):
                vis_feat = vis_feat.detach().cpu().numpy()
            if torch.is_tensor(task_feat):
                task_feat = task_feat.detach().cpu().numpy()

            self.memory.memory['vis_feats'][idx] = np.array(vis_feat).reshape(-1)
            self.memory.memory['task_feats'][idx] = np.array(task_feat).reshape(-1)
            refreshed += 1

        if refreshed > 0:
            # A resumed source memory may have been encoded with a different
            # visual pooling mode. Its FAISS dimensions must match the new
            # per-entry features before rebuilding the indices.
            vis_dims = {np.asarray(feat).size for feat in self.memory.memory['vis_feats']}
            task_dims = {np.asarray(feat).size for feat in self.memory.memory['task_feats']}
            if len(vis_dims) != 1 or len(task_dims) != 1:
                raise ValueError(
                    'Memory refresh left mixed feature dimensions; refresh all '
                    'entries or rebuild the memory before retrieval'
                )
            self.memory.vis_feat_dim = vis_dims.pop()
            self.memory.task_feat_dim = task_dims.pop()
            self.memory._rebuild_faiss_indices()
            print(f"[memory-refresh] refreshed features for {refreshed} memory entries")

        if self.cost_profiler is not None:
            self.cost_profiler.record_duration(
                "memory_refresh",
                time.perf_counter() - profile_started_at,
                items=refreshed,
                details={"task_names": task_names, "memory_entries": len(self.memory)},
            )

        return refreshed

    def train_memory_encoder(self, step, L, cur_task_name, RL_agent, device):
        # Clear memory each time to keep recent experiences and relevant actions without extra insertion hyperparameters
        self._reset_memory_for_rebuild(cur_task_name)

        # Each call follows a VLM update
        # if step >= 30000:  # warming up
        #     # self.memory.recompute_all_features(VLM_agent, cur_task_name)
        #     self.memory.clear()
        if self.all_final_indices is not None:
            for i in self.all_final_indices:
                vis_feat = RL_agent.get_encoder_feat_baseline(self.obses_ft[i])
                if vis_feat.dim() == 2 and vis_feat.shape[0] == 1:
                    vis_feat = vis_feat.squeeze(0)  # Reshape (1, -) to (-,)
                # Add to memory
                self.memory.add_experience(
                    obs=torch.as_tensor(self.obses_ft[i], device=self.device).float(),
                    rl_action=torch.as_tensor(self.rl_actions_ft[i], device=self.device).float(),
                    vlm_action=torch.as_tensor(self.vlm_actions_ft[i], device=self.device).float(),
                    reward=self.rewards_ft[i],
                    next_obs=torch.as_tensor(self.next_obses_ft[i], device=self.device).float(),
                    not_dones=self.not_done_ft[i],
                    task_name=self.task_name_ft[i],
                    vis_feat=vis_feat,
                    task_feat=None)
            self.memory_count = self.memory_count + 1
        else:
            pass
            sys.exit()

    def train_memory_encoder_expert(self, step, L, cur_task_name, RL_agent, device):
        # Clear memory each time to keep recent experiences and relevant actions without extra insertion hyperparameters
        self._reset_memory_for_rebuild(cur_task_name)

        # Each call follows a VLM update
        # if step >= 30000:  # warming up
        #     # self.memory.recompute_all_features(VLM_agent, cur_task_name)
        #     self.memory.clear()
        if self.all_final_indices is not None:
            for i in self.all_final_indices:
                vis_feat = RL_agent.get_encoder_expert_feat_baseline(self.obses_ft[i])
                if vis_feat.dim() == 2 and vis_feat.shape[0] == 1:
                    vis_feat = vis_feat.squeeze(0)  # Reshape (1, -) to (-,)
                # Add to memory
                self.memory.add_experience(
                    obs=torch.as_tensor(self.obses_ft[i], device=self.device).float(),
                    rl_action=torch.as_tensor(self.rl_actions_ft[i], device=self.device).float(),
                    vlm_action=torch.as_tensor(self.vlm_actions_ft[i], device=self.device).float(),
                    reward=self.rewards_ft[i],
                    next_obs=torch.as_tensor(self.next_obses_ft[i], device=self.device).float(),
                    not_dones=self.not_done_ft[i],
                    task_name=self.task_name_ft[i],
                    vis_feat=vis_feat,
                    task_feat=None)
            self.memory_count = self.memory_count + 1
            print(
                f"memory_count: {self.memory_count}; "
                f"memory_len: {len(self.memory.memory['indices'])};---------------")
            L.log('train/{}/memory_len'.format(cur_task_name), len(self.memory.memory['indices']), step)

        else:
            pass
            sys.exit()

    def __len__(self):
        return self.capacity if self.full else self.idx

    def save_memory(self, memory_dir, step=0, stage='target'):
        if not self.should_use_rehearsal or not hasattr(self, 'memory'):
            return None
        if len(self.memory) == 0:
            return None
        make_dir(memory_dir)
        filename = f"{stage}_memory_step_{int(step)}.pkl"
        filepath = os.path.join(memory_dir, filename)
        profile_started_at = time.perf_counter()
        self.memory.save(filepath)
        if self.cost_profiler is not None:
            self.cost_profiler.record_duration(
                "memory_snapshot_save",
                time.perf_counter() - profile_started_at,
                items=len(self.memory),
                details={"path": filepath, "file_bytes": os.path.getsize(filepath)},
            )
        return filepath

    def load_memory(self, filepath):
        if not self.should_use_rehearsal or not hasattr(self, 'memory'):
            return False
        self.memory.load(filepath)
        # A memory snapshot contains its original thresholds. Keep the
        # experiment's requested merge threshold after restoring the data.
        self.memory.vis_similarity_threshold = self.memory_merge_similarity_threshold
        self.memory.task_similarity_threshold = self.memory_merge_similarity_threshold
        self.memory_count = 1 if len(self.memory) > 0 else 0
        return True

    def save_vlm_buffer(self, vlm_buffer_dir, step=0, stage='target'):
        if not getattr(self, 'should_vlm_buffer', False) or not hasattr(self, 'vlm_buffer'):
            return None
        make_dir(vlm_buffer_dir)
        filename = f"{stage}_vlm_buffer_step_{int(step)}.pkl"
        filepath = os.path.join(vlm_buffer_dir, filename)
        self.vlm_buffer.save_state(filepath)
        return filepath

    def load_vlm_buffer(self, filepath):
        if not getattr(self, 'should_vlm_buffer', False) or not hasattr(self, 'vlm_buffer'):
            return False
        self.vlm_buffer.load_state(filepath)
        return True


class HybridReplayBuffer(object):
    def __init__(self, obs_shape, action_shape, per_task_capacity, batch_size, device,
                 image_size, env_name="", pre_image_size=100):
        """
        Args:
            per_task_capacity: Capacity per task (e.g. 10000)
            batch_size: Total batch size
        """
        self.per_task_capacity = per_task_capacity
        self.batch_size = batch_size
        self.device = device
        self.image_size = image_size
        self.pre_image_size = pre_image_size

        # Store dimensions
        self.obs_shape = obs_shape
        self.action_shape = action_shape
        obs_dtype = np.uint8 if len(obs_shape) == 3 else np.float32
        self.obs_dtype = obs_dtype

        # Environment mapping
        if env_name == "carla":
            self.env_name2id = carla_env_name2id
        elif env_name == "metaworld":
            self.env_name2id = metaworld_mt_10
        elif env_name == "walker":
            self.env_name2id = walker_env_name2id
        elif env_name == "manipulator":
            self.env_name2id = manipulator_env_name2id
        elif env_name == "quadruped":
            self.env_name2id = quadruped_env_name2id
        elif env_name == "mixed_2d":
            self.env_name2id = mixed_2d_env_name2id
        elif env_name == "cross_domain_2d_carla":
            self.env_name2id = cross_domain_2d_carla_env_name2id
        elif env_name == "atari":
            self.env_name2id = atari_env_name2id
        elif env_name == "atari_freeway":
            self.env_name2id = atari_freeway_env_name2id
        else:
            raise ValueError(f"Unknown env_name: {env_name}")

        # Preserve task order with OrderedDict
        # key: task_id, value: {'obses': ..., 'idx': ..., 'full': ...}
        self.task_buffers = OrderedDict()
        self.task_names = {}  # task_id -> task_name

        # ID of the task currently being trained
        self.current_task_id = None

    def add_task(self, task_name):
        """
        Create a separate buffer when starting a new task.
        Args:
            task_name: Task name, e.g. "reach-v1"
        """
        task_id = self.env_name2id[task_name]

        # Reject duplicate tasks
        if task_id in self.task_buffers:
            raise ValueError(f"Task {task_name} (id={task_id}) already exists!")

        # Create the task buffer
        buffer = {
            'obses': np.empty((self.per_task_capacity, *self.obs_shape), dtype=self.obs_dtype),
            'next_obses': np.empty((self.per_task_capacity, *self.obs_shape), dtype=self.obs_dtype),
            'actions': np.empty((self.per_task_capacity, *self.action_shape), dtype=np.float32),
            'rewards': np.empty((self.per_task_capacity, 1), dtype=np.float32),
            'not_dones': np.empty((self.per_task_capacity, 1), dtype=np.float32),
            'vlm_actions': np.empty((self.per_task_capacity, *self.action_shape), dtype=np.float32),
            'task_ids': np.full((self.per_task_capacity, 1), task_id, dtype=np.int32),  # Fixed task_id
            'idx': 0,
            'full': False,
            'size': 0  # Number of stored records
        }

        self.task_buffers[task_id] = buffer
        self.task_names[task_id] = task_name
        self.current_task_id = task_id

        print(f"Added task {task_name} (id={task_id}), capacity={self.per_task_capacity}")
        print(
            f"Total tasks: {len(self.task_buffers)}, total capacity: {len(self.task_buffers) * self.per_task_capacity}")

    def add(self, obs, RL_action, VLM_action, reward, next_obs, done, task_name):
        """
        Add an experience to the current task buffer.
        """
        task_id = self.env_name2id[task_name]

        # Ensure the task has been added
        if task_id not in self.task_buffers:
            raise ValueError(f"Task {task_name} not added! Call add_task() first.")

        buffer = self.task_buffers[task_id]
        idx = buffer['idx']

        # Store data
        np.copyto(buffer['obses'][idx], obs)
        np.copyto(buffer['actions'][idx], RL_action)
        np.copyto(buffer['vlm_actions'][idx], VLM_action)
        np.copyto(buffer['rewards'][idx], reward)
        np.copyto(buffer['next_obses'][idx], next_obs)
        np.copyto(buffer['not_dones'][idx], not done)
        # task_ids are preset and need no repeated copying

        # Update the pointer and status
        buffer['idx'] = (idx + 1) % self.per_task_capacity
        buffer['full'] = buffer['full'] or (buffer['idx'] == 0)
        buffer['size'] = min(buffer['size'] + 1, self.per_task_capacity)

    def _get_uniform_idxs(self, buffer, n_samples):
        """
        Sample n_samples indices uniformly from one task buffer.
        """
        size = buffer['size']
        if size == 0:
            return np.array([], dtype=np.int64)

        # Sample valid indices from 0 to size - 1
        return np.random.randint(0, size, size=n_samples)

    def sample(self, n=None):
        """
        Sample the same number of records from each task.
        """
        if n is None:
            n = self.batch_size

        n_tasks = len(self.task_buffers)
        if n_tasks == 0:
            raise ValueError("No tasks in buffer!")

        # Divide the sample count equally among tasks
        samples_per_task = n // n_tasks
        remainder = n % n_tasks  # Distribute the remainder randomly

        all_obses, all_actions, all_vlm_actions = [], [], []
        all_rewards, all_next_obses, all_not_dones, all_task_ids = [], [], [], []

        # Sample uniformly across tasks
        for i, (task_id, buffer) in enumerate(self.task_buffers.items()):
            # Target sample count for this task
            n_samples = samples_per_task + (1 if i < remainder else 0)

            if buffer['size'] == 0:
                continue  # Skip empty buffers

            idxs = self._get_uniform_idxs(buffer, n_samples)

            if len(idxs) == 0:
                continue

            # Collect data for this task
            all_obses.append(buffer['obses'][idxs])
            all_actions.append(buffer['actions'][idxs])
            all_vlm_actions.append(buffer['vlm_actions'][idxs])
            all_rewards.append(buffer['rewards'][idxs])
            all_next_obses.append(buffer['next_obses'][idxs])
            all_not_dones.append(buffer['not_dones'][idxs])
            all_task_ids.append(buffer['task_ids'][idxs])

        # Combine data from all tasks
        if len(all_obses) == 0:
            raise ValueError("All task buffers are empty!")

        obses = np.concatenate(all_obses, axis=0)
        actions = np.concatenate(all_actions, axis=0)
        vlm_actions = np.concatenate(all_vlm_actions, axis=0)
        rewards = np.concatenate(all_rewards, axis=0)
        next_obses = np.concatenate(all_next_obses, axis=0)
        not_dones = np.concatenate(all_not_dones, axis=0)
        task_ids = np.concatenate(all_task_ids, axis=0)

        # Shuffle to avoid ordering by task
        perm = np.random.permutation(len(obses))

        return (
            torch.as_tensor(obses[perm], device=self.device).float(),
            torch.as_tensor(actions[perm], device=self.device),
            torch.as_tensor(vlm_actions[perm], device=self.device),
            torch.as_tensor(rewards[perm], device=self.device),
            torch.as_tensor(next_obses[perm], device=self.device).float(),
            torch.as_tensor(not_dones[perm], device=self.device),
            torch.as_tensor(task_ids[perm], device=self.device)
        )

    def sample_ratio(self, n=None, aug_funcs=None, current_task_ratio=0.6):
        """
        Give the current task the largest share and divide the rest equally among past tasks.

        Args:
            n: Sample count, default batch_size
            current_task_ratio: Current task fraction (default 0.6, suggested range 0.5 to 0.9)

        Example:
            Three tasks with task2 active
            - task2: 60% sampling
            - task1, task3: 20% each
        """
        if n is None:
            n = self.batch_size

        n_tasks = len(self.task_buffers)
        if n_tasks == 0:
            raise ValueError("No tasks in buffer!")

        # Sample directly when only one task exists
        if n_tasks == 1:
            task_id = list(self.task_buffers.keys())[0]
            buffer = self.task_buffers[task_id]

            if buffer['size'] == 0:
                raise ValueError("All task buffers are empty!")

            idxs = self._get_uniform_idxs(buffer, min(n, buffer['size']))
            return self._build_return(buffer, idxs)

        # ========== Proportional sampling across tasks ==========
        current_task_id = self.current_task_id

        task_sample_counts = {}

        if current_task_id is not None and current_task_id in self.task_buffers:
            # Allocate current_task_ratio to the current task
            current_count = int(n * current_task_ratio)
            task_sample_counts[current_task_id] = current_count

            # Split the remainder equally among past tasks
            history_tasks = [tid for tid in self.task_buffers.keys() if tid != current_task_id]
            n_history = len(history_tasks)

            if n_history > 0:
                remaining = n - current_count
                per_history = remaining // n_history
                remainder = remaining - per_history * n_history

                for i, tid in enumerate(history_tasks):
                    extra = 1 if i < remainder else 0
                    task_sample_counts[tid] = per_history + extra
        else:
            # Divide equally among all tasks if none is active
            per_task = n // n_tasks
            remainder = n % n_tasks
            for i, tid in enumerate(self.task_buffers.keys()):
                task_sample_counts[tid] = per_task + (1 if i < remainder else 0)

        # ========== Sample from each task ==========
        all_data = {key: [] for key in ['obses', 'actions', 'vlm_actions',
                                        'rewards', 'next_obses', 'not_dones', 'task_ids']}

        for task_id, requested_count in task_sample_counts.items():
            buffer = self.task_buffers[task_id]

            # Count available samples and allow replacement if needed
            available = buffer['size']
            if available == 0:
                continue

            # Sample normally first, then fill any shortfall with replacement
            idxs = self._get_uniform_idxs(buffer, min(requested_count, available))

            if requested_count > available:
                # Draw extra samples to fill the batch
                fill_idxs = self._get_uniform_idxs(buffer, requested_count - available)
                idxs = np.concatenate([idxs, fill_idxs])

            # Collect data
            # all_data['obses'].append(buffer['obses'][idxs])
            # all_data['actions'].append(buffer['actions'][idxs])
            # all_data['vlm_actions'].append(buffer['vlm_actions'][idxs])
            # all_data['rewards'].append(buffer['rewards'][idxs])
            # all_data['next_obses'].append(buffer['next_obses'][idxs])
            # all_data['not_dones'].append(buffer['not_dones'][idxs])
            # all_data['task_ids'].append(buffer['task_ids'][idxs])

            obses = buffer['obses'][idxs]
            next_obses = buffer['next_obses'][idxs]

            # Apply data augmentation
            if aug_funcs is not None:
                for aug, func in aug_funcs.items():
                    if 'crop' in aug or 'cutout' in aug:
                        obses = func(obses)
                        next_obses = func(next_obses)
                    elif 'translate' in aug:
                        # Requires center_crop_images
                        og_obses = center_crop_images(obses, self.pre_image_size)
                        og_next_obses = center_crop_images(next_obses, self.pre_image_size)
                        obses, rndm_idxs = func(og_obses, self.image_size, return_random_idxs=True)
                        next_obses = func(og_next_obses, self.image_size, **rndm_idxs)

            all_data['obses'].append(obses)
            all_data['next_obses'].append(next_obses)
            all_data['actions'].append(buffer['actions'][idxs])
            all_data['vlm_actions'].append(buffer['vlm_actions'][idxs])
            all_data['rewards'].append(buffer['rewards'][idxs])
            all_data['not_dones'].append(buffer['not_dones'][idxs])
            all_data['task_ids'].append(buffer['task_ids'][idxs])

        if len(all_data['obses']) == 0:
            raise ValueError("All task buffers are empty!")

        # Build the shuffled batch directly. This avoids concatenate(...), then
        # obses[perm], which briefly requires multiple contiguous CPU image
        # batches and can fail when replay buffers already occupy most RAM.
        total = sum(len(chunk) for chunk in all_data['obses'])
        perm = np.random.permutation(total)
        obs_batch = np.empty((total, *all_data['obses'][0].shape[1:]), dtype=all_data['obses'][0].dtype)
        next_obs_batch = np.empty((total, *all_data['next_obses'][0].shape[1:]), dtype=all_data['next_obses'][0].dtype)
        action_batch = np.empty((total, *all_data['actions'][0].shape[1:]), dtype=all_data['actions'][0].dtype)
        vlm_action_batch = np.empty((total, *all_data['vlm_actions'][0].shape[1:]), dtype=all_data['vlm_actions'][0].dtype)
        reward_batch = np.empty((total, *all_data['rewards'][0].shape[1:]), dtype=all_data['rewards'][0].dtype)
        not_done_batch = np.empty((total, *all_data['not_dones'][0].shape[1:]), dtype=all_data['not_dones'][0].dtype)
        task_id_batch = np.empty((total, *all_data['task_ids'][0].shape[1:]), dtype=all_data['task_ids'][0].dtype)

        cursor = 0
        for i, obs_chunk in enumerate(all_data['obses']):
            count = len(obs_chunk)
            dst = perm[cursor:cursor + count]
            obs_batch[dst] = obs_chunk
            next_obs_batch[dst] = all_data['next_obses'][i]
            action_batch[dst] = all_data['actions'][i]
            vlm_action_batch[dst] = all_data['vlm_actions'][i]
            reward_batch[dst] = all_data['rewards'][i]
            not_done_batch[dst] = all_data['not_dones'][i]
            task_id_batch[dst] = all_data['task_ids'][i]
            cursor += count

        return (
            torch.as_tensor(obs_batch, device=self.device).float(),
            torch.as_tensor(action_batch, device=self.device),
            torch.as_tensor(vlm_action_batch, device=self.device),
            torch.as_tensor(reward_batch, device=self.device),
            torch.as_tensor(next_obs_batch, device=self.device).float(),
            torch.as_tensor(not_done_batch, device=self.device),
            torch.as_tensor(task_id_batch, device=self.device)
        )

    def _build_return(self, buffer, idxs):
        """Build the return tuple."""
        return (
            torch.as_tensor(buffer['obses'][idxs], device=self.device).float(),
            torch.as_tensor(buffer['actions'][idxs], device=self.device),
            torch.as_tensor(buffer['vlm_actions'][idxs], device=self.device),
            torch.as_tensor(buffer['rewards'][idxs], device=self.device),
            torch.as_tensor(buffer['next_obses'][idxs], device=self.device).float(),
            torch.as_tensor(buffer['not_dones'][idxs], device=self.device),
            torch.as_tensor(buffer['task_ids'][idxs], device=self.device)
        )

    def sample_rad(self, aug_funcs, n=None):
        """Sample with data augmentation."""
        if n is None:
            n = self.batch_size

        # Start with a uniform sample of raw data
        n_tasks = len(self.task_buffers)
        samples_per_task = n // n_tasks
        remainder = n % n_tasks

        all_obses, all_next_obses = [], []
        all_actions, all_vlm_actions, all_rewards, all_not_dones, all_task_ids = [], [], [], [], []

        for i, (task_id, buffer) in enumerate(self.task_buffers.items()):
            n_samples = samples_per_task + (1 if i < remainder else 0)
            if buffer['size'] == 0:
                continue

            idxs = self._get_uniform_idxs(buffer, n_samples)
            if len(idxs) == 0:
                continue

            obses = buffer['obses'][idxs]
            next_obses = buffer['next_obses'][idxs]

            # Apply data augmentation
            if aug_funcs:
                for aug, func in aug_funcs.items():
                    if 'crop' in aug or 'cutout' in aug:
                        obses = func(obses)
                        next_obses = func(next_obses)
                    elif 'translate' in aug:
                        # Requires center_crop_images
                        og_obses = center_crop_images(obses, self.pre_image_size)
                        og_next_obses = center_crop_images(next_obses, self.pre_image_size)
                        obses, rndm_idxs = func(og_obses, self.image_size, return_random_idxs=True)
                        next_obses = func(og_next_obses, self.image_size, **rndm_idxs)

            all_obses.append(obses)
            all_next_obses.append(next_obses)
            all_actions.append(buffer['actions'][idxs])
            all_vlm_actions.append(buffer['vlm_actions'][idxs])
            all_rewards.append(buffer['rewards'][idxs])
            all_not_dones.append(buffer['not_dones'][idxs])
            all_task_ids.append(buffer['task_ids'][idxs])

        # Combine and shuffle
        obses = np.concatenate(all_obses, axis=0)
        next_obses = np.concatenate(all_next_obses, axis=0)
        actions = np.concatenate(all_actions, axis=0)
        vlm_actions = np.concatenate(all_vlm_actions, axis=0)
        rewards = np.concatenate(all_rewards, axis=0)
        not_dones = np.concatenate(all_not_dones, axis=0)
        task_ids = np.concatenate(all_task_ids, axis=0)

        perm = np.random.permutation(len(obses))

        return (
            torch.as_tensor(obses[perm], device=self.device).float(),
            torch.as_tensor(actions[perm], device=self.device),
            torch.as_tensor(vlm_actions[perm], device=self.device),
            torch.as_tensor(rewards[perm], device=self.device),
            torch.as_tensor(next_obses[perm], device=self.device).float(),
            torch.as_tensor(not_dones[perm], device=self.device),
            torch.as_tensor(task_ids[perm], device=self.device)
        )

    def __len__(self):
        """Return the total number of experiences across tasks."""
        return sum(buffer['size'] for buffer in self.task_buffers.values())

    def get_task_sizes(self):
        """Return the experience count for each task."""
        return {self.task_names[tid]: buf['size'] for tid, buf in self.task_buffers.items()}


class VLMBatchSampler:
    """
    Buffer for VLM fine-tuning.
    Features:
    1. Compute returns after the episode ends
    2. Store images in NumPy arrays and text and actions in lists
    3. Sample uniformly across tasks to build the fine-tuning dataset
    """

    def __init__(self, obs_shape, per_task_capacity, batch_size, device,
                 env_name="", discount=0.99):
        """
        Args:
            obs_shape: Image observation shape (C, H, W)
            per_task_capacity: Maximum experiences per task
            batch_size: Batch size for building the fine-tuning dataset
            device: torch device
            env_name: Environment name for task_id mapping
            discount: return discount factor
        """
        self.per_task_capacity = per_task_capacity
        self.batch_size = batch_size
        self.device = device
        self.discount = discount
        self.obs_shape = obs_shape
        self.env_name = env_name

        # Use NumPy for memory-efficient image storage and augmentation
        obs_dtype = np.uint8 if len(obs_shape) == 3 else np.float32
        self.obs_dtype = obs_dtype

        # Reuse the environment mapping
        self.env_name2id = self._get_env_mapping(env_name)

        # Task management
        self.task_buffers = OrderedDict()  # task_id -> buffer dict
        self.task_names = {}  # task_id -> task_name
        self.current_task_id = None

        # Cache the current episode for return computation
        self._current_episode_buffer = None

    def _get_env_mapping(self, env_name):
        # Environment mapping
        if env_name == "carla":
            self.env_name2id = carla_env_name2id
        elif env_name == "metaworld":
            self.env_name2id = metaworld_mt_10
        elif env_name == "walker":
            self.env_name2id = walker_env_name2id
        elif env_name == "manipulator":
            self.env_name2id = manipulator_env_name2id
        elif env_name == "quadruped":
            self.env_name2id = quadruped_env_name2id
        elif env_name == "mixed_2d":
            self.env_name2id = mixed_2d_env_name2id
        elif env_name == "cross_domain_2d_carla":
            self.env_name2id = cross_domain_2d_carla_env_name2id
        elif env_name == "atari":
            self.env_name2id = atari_env_name2id
        elif env_name == "atari_freeway":
            self.env_name2id = atari_freeway_env_name2id
        else:
            raise ValueError(f"Unknown env_name: {env_name}")

        return self.env_name2id

    def add_task(self, task_name):
        """
        Create a separate buffer for the new task.
        """
        task_id = self.env_name2id[task_name]

        if task_id in self.task_buffers:
            raise ValueError(f"Task {task_name} (id={task_id}) already exists!")

        # Initialize mixed storage for the buffer
        buffer = {
            # numpy arrays store images for efficient memory access
            'obses_ft': np.empty((self.per_task_capacity, *self.obs_shape), dtype=self.obs_dtype),
            'next_obses_ft': np.empty((self.per_task_capacity, *self.obs_shape), dtype=self.obs_dtype),

            # list storage supports variable-length data
            'vlm_obses_ft': [],  # VLM input (text description or image path)
            'task_name_ft': [],  # Task name
            'rl_actions_ft': [],  # RL policy action
            'vlm_actions_ft': [],  # VLM generated action
            'rewards_ft': [],  # Immediate reward
            'returns_ft': [],  # Computed return
            'not_done_ft': [],  # Episode termination flag

            # episode cache for deferred return computation
            'rewards_one_episode': [],
            'not_done_one_episode': [],

            # Pointer
            'idx': 0,
            'size': 0,
            'full': False,
        }

        self.task_buffers[task_id] = buffer
        self.task_names[task_id] = task_name
        self.current_task_id = task_id
        self._current_episode_buffer = buffer  # Point to the buffer for the current episode

        print(f"[VLMBatchSampler] Added task {task_name} (id={task_id})")

    def add(self, obs, vlm_obs, RL_action, VLM_action, reward, return_rl, next_obs,
            done, task_name):
        """
        Add one transition.
        Args:
            obs: Current image observation as a NumPy array
            vlm_obs: VLM input (encoded image or text description)
            RL_action: RL policy action
            VLM_action: VLM generated action
            reward: Environment reward
            next_obs: Next observation
            done: Whether the episode has ended
            task_name: Task name
        """
        task_id = self.env_name2id[task_name]
        if task_id not in self.task_buffers:
            raise ValueError(f"Task {task_name} not added! Call add_task() first.")

        buffer = self.task_buffers[task_id]

        # Check capacity
        # if buffer['full']:
        #     print(f"[Warning] Task {task_name} buffer full, overwriting old data")

        idx = buffer['idx']

        # Copy images into contiguous NumPy storage
        np.copyto(buffer['obses_ft'][idx], obs)
        np.copyto(buffer['next_obses_ft'][idx], next_obs)

        # Append other data to lists
        buffer['vlm_obses_ft'].append(vlm_obs)
        buffer['task_name_ft'].append(task_name)
        buffer['rl_actions_ft'].append(RL_action)
        buffer['vlm_actions_ft'].append(VLM_action)
        buffer['rewards_ft'].append(float(reward))
        buffer['not_done_ft'].append(float(not done))

        # episode cache for computing returns
        buffer['returns_ft'].append(float(return_rl))

        # Update the pointer
        buffer['idx'] = (idx + 1) % self.per_task_capacity
        buffer['full'] = buffer['full'] or (buffer['idx'] == 0)
        buffer['size'] = min(buffer['size'] + 1, self.per_task_capacity)

    def _get_uniform_idxs(self, buffer, n_samples):
        """Sample indices uniformly from one buffer."""
        size = buffer['size']
        if size == 0:
            return np.array([], dtype=np.int64)
        # Sample valid records
        return np.random.randint(0, size, size=n_samples)

    def sample(self, n=None, return_raw=False):
        """
        Build the VLM fine-tuning dataset by sampling uniformly across tasks.
        Args:
            n: Total samples, default self.batch_size
            return_raw: Whether to return raw NumPy arrays and lists instead of tensors
        Returns:
            If return_raw=False (default):
                vlm_obses, obses, actions, returns, task_names (tensors/lists)
            If return_raw=True:
                Raw data for saving to disk
        """
        if n is None:
            n = self.batch_size

        n_tasks = len(self.task_buffers)
        if n_tasks == 0:
            raise ValueError("No tasks in buffer!")

        # Allocate samples equally
        samples_per_task = n // n_tasks
        remainder = n % n_tasks

        all_vlm_obses = []
        all_obses = []
        all_next_obses = []
        all_rl_actions = []
        all_vlm_actions = []
        all_returns = []
        all_rewards = []
        all_not_dones = []
        all_task_names = []

        # Sample uniformly from each task
        for i, (task_id, buffer) in enumerate(self.task_buffers.items()):
            n_samples = samples_per_task + (1 if i < remainder else 0)

            if buffer['size'] == 0:
                continue

            idxs = self._get_uniform_idxs(buffer, n_samples)
            if len(idxs) == 0:
                continue

            # Collect data using individual indices for lists
            for idx in idxs:
                all_vlm_obses.append(buffer['vlm_obses_ft'][idx])
                all_obses.append(buffer['obses_ft'][idx])
                all_next_obses.append(buffer['next_obses_ft'][idx])
                all_rl_actions.append(buffer['rl_actions_ft'][idx])
                all_vlm_actions.append(buffer['vlm_actions_ft'][idx])
                all_returns.append(buffer['returns_ft'][idx])
                all_rewards.append(buffer['rewards_ft'][idx])
                all_not_dones.append(buffer['not_done_ft'][idx])
                all_task_names.append(buffer['task_name_ft'][idx])

        if len(all_obses) == 0:
            raise ValueError("All task buffers are empty!")

        # Shuffle the records
        perm = np.random.permutation(len(all_obses))

        # Apply the permutation
        all_vlm_obses = [all_vlm_obses[i] for i in perm]
        all_obses = np.stack([all_obses[i] for i in perm])
        all_next_obses = np.stack([all_next_obses[i] for i in perm])
        all_rl_actions = [all_rl_actions[i] for i in perm]
        all_vlm_actions = [all_vlm_actions[i] for i in perm]
        all_returns = np.array([all_returns[i] for i in perm], dtype=np.float32)
        all_rewards = np.array([all_rewards[i] for i in perm], dtype=np.float32)
        all_not_dones = np.array([all_not_dones[i] for i in perm], dtype=np.float32)
        all_task_names = [all_task_names[i] for i in perm]

        if return_raw:
            # Return raw data for saving
            return {
                'vlm_obses': all_vlm_obses,
                'obses': all_obses,
                'next_obses': all_next_obses,
                'rl_actions': all_rl_actions,
                'vlm_actions': all_vlm_actions,
                'returns': all_returns,
                'rewards': all_rewards,
                'not_dones': all_not_dones,
                'task_names': all_task_names,
            }

        # Convert to tensors using floats for images
        return {
            'vlm_obses': all_vlm_obses,  # Keep as a list since entries may be strings
            'obses': torch.as_tensor(all_obses, device=self.device).float() / 255.0,  # Normalize
            'next_obses': torch.as_tensor(all_next_obses, device=self.device).float() / 255.0,
            'rl_actions': torch.as_tensor(np.stack(all_rl_actions), device=self.device),
            'vlm_actions': torch.as_tensor(np.stack(all_vlm_actions), device=self.device),
            'returns': torch.as_tensor(all_returns, device=self.device).unsqueeze(1),
            'rewards': torch.as_tensor(all_rewards, device=self.device).unsqueeze(1),
            'not_dones': torch.as_tensor(all_not_dones, device=self.device).unsqueeze(1),
            'task_names': all_task_names,
        }

    def sample_for_vlm_finetune(self, n=None):
        """
        Sample data in the VLM fine-tuning format.
        Return data suitable for supervised fine-tuning (SFT).
        """
        data = self.sample(n=n, return_raw=True)

        # Build VLM training examples
        # Format: [vlm_obs] -> target_action (RL_action or VLM_action weighted by return)
        training_samples = []

        for i in range(len(data['obses'])):
            sample = {
                'input': data['vlm_obses'][i],  # VLM input (image or text)
                'rl_action': data['rl_actions'][i],  # RL expert action
                'vlm_action': data['vlm_actions'][i],  # VLM current action
                'return': data['returns'][i],  # Used for weighting or filtering
                'reward': data['rewards'][i],
                'task': data['task_names'][i],
                'obs': data['obses'][i],  # Original image for VLM encoding
                'next_obs': data['next_obses'][i],  # Original image for VLM encoding
                'not_done': data['not_dones'][i],  # Original image for VLM encoding
            }
            training_samples.append(sample)

        return training_samples

    def sample_weighted(self, n=None, current_task_ratio=0.8, return_raw=False):
        """
        Allocate the requested fraction to the current task and split the rest equally among past tasks.

        Args:
            n: Total samples, default self.batch_size
            current_task_ratio: Current task fraction (0.0 to 1.0, default 0.8)
                                Past tasks share (1 - current_task_ratio) equally
            return_raw: Keep individual samples to avoid stacking observations of different shapes across tasks

        Returns:
            Return tensors as in sample() by default, or individual samples if return_raw=True
        """
        if n is None:
            n = self.batch_size

        n_tasks = len(self.task_buffers)
        if n_tasks == 0:
            raise ValueError("No tasks in buffer!")

        # Identify current and past tasks
        if self.current_task_id is None or self.current_task_id not in self.task_buffers:
            # Fall back to uniform sampling if no task is active
            return self.sample(n=n, return_raw=return_raw)

        current_id = self.current_task_id
        old_task_ids = [tid for tid in self.task_buffers.keys() if tid != current_id]
        n_old = len(old_task_ids)

        # Compute sample counts
        current_n = int(n * current_task_ratio)
        remaining_n = n - current_n

        if n_old > 0:
            # Split the remainder equally among past tasks
            old_n_per_task = remaining_n // n_old
            old_remainder = remaining_n % n_old
            print(f"有旧任务，个数为:{n_old}")
            print(f"old_n_per_task:{old_n_per_task}")
            print(f"old_remainder:{old_remainder}")
        else:
            # Allocate all samples to the current task if there are no past tasks
            current_n = n
            old_n_per_task = 0
            old_remainder = 0
            print("没有旧任务，当前任务占全部")

        # Build a sampling plan {task_id: n_samples}
        sample_plan = {current_id: current_n}
        for i, old_id in enumerate(old_task_ids):
            # Give leftover samples to the first few past tasks
            extra = 1 if i < old_remainder else 0
            sample_plan[old_id] = old_n_per_task + extra

        # Reuse the sampling logic from sample with sample_plan
        all_vlm_obses = []
        all_obses = []
        all_next_obses = []
        all_rl_actions = []
        all_vlm_actions = []
        all_returns = []
        all_rewards = []
        all_not_dones = []
        all_task_names = []
        print("sample_plan.items():", sample_plan.items())
        for task_id, n_samples in sample_plan.items():
            buffer = self.task_buffers[task_id]

            if buffer['size'] == 0 or n_samples == 0:
                continue

            # Cap the count at the actual buffer size
            n_samples = min(n_samples, buffer['size'])
            idxs = self._get_uniform_idxs(buffer, n_samples)

            if len(idxs) == 0:
                continue

            # Collect data
            for idx in idxs:
                all_vlm_obses.append(buffer['vlm_obses_ft'][idx])
                all_obses.append(buffer['obses_ft'][idx])
                all_next_obses.append(buffer['next_obses_ft'][idx])
                all_rl_actions.append(buffer['rl_actions_ft'][idx])
                all_vlm_actions.append(buffer['vlm_actions_ft'][idx])
                all_returns.append(buffer['returns_ft'][idx])
                all_rewards.append(buffer['rewards_ft'][idx])
                all_not_dones.append(buffer['not_done_ft'][idx])
                all_task_names.append(buffer['task_name_ft'][idx])

        if len(all_obses) == 0:
            raise ValueError("All task buffers are empty!")

        # Shuffle to avoid ordering by task
        perm = np.random.permutation(len(all_obses))

        if return_raw:
            # Cross-domain source and target observations can have different
            # shapes. VLM fine-tuning consumes individual examples, so avoid
            # stacking RL observations or actions across tasks here.
            return {
                'vlm_obses': [all_vlm_obses[i] for i in perm],
                'obses': [all_obses[i] for i in perm],
                'next_obses': [all_next_obses[i] for i in perm],
                'rl_actions': [all_rl_actions[i] for i in perm],
                'vlm_actions': [all_vlm_actions[i] for i in perm],
                'returns': [all_returns[i] for i in perm],
                'rewards': [all_rewards[i] for i in perm],
                'not_dones': [all_not_dones[i] for i in perm],
                'task_names': [all_task_names[i] for i in perm],
            }

        all_vlm_obses = [all_vlm_obses[i] for i in perm]
        all_obses = np.stack([all_obses[i] for i in perm])
        all_next_obses = np.stack([all_next_obses[i] for i in perm])
        all_rl_actions = [all_rl_actions[i] for i in perm]
        all_vlm_actions = [all_vlm_actions[i] for i in perm]
        all_returns = np.array([all_returns[i] for i in perm], dtype=np.float32)
        all_rewards = np.array([all_rewards[i] for i in perm], dtype=np.float32)
        all_not_dones = np.array([all_not_dones[i] for i in perm], dtype=np.float32)
        all_task_names = [all_task_names[i] for i in perm]

        return {
            'vlm_obses': all_vlm_obses,
            'obses': torch.as_tensor(all_obses, device=self.device).float() / 255.0,
            'next_obses': torch.as_tensor(all_next_obses, device=self.device).float() / 255.0,
            'rl_actions': torch.as_tensor(np.stack(all_rl_actions), device=self.device),
            'vlm_actions': torch.as_tensor(np.stack(all_vlm_actions), device=self.device),
            'returns': torch.as_tensor(all_returns, device=self.device).unsqueeze(1),
            'rewards': torch.as_tensor(all_rewards, device=self.device).unsqueeze(1),
            'not_dones': torch.as_tensor(all_not_dones, device=self.device).unsqueeze(1),
            'task_names': all_task_names,
        }

    def sample_weighted_for_vlm_finetune(self, n=None, current_task_ratio=0.8):
        """
        Sample proportionally and return data in the VLM fine-tuning format.
        """
        data = self.sample_weighted(
            n=n, current_task_ratio=current_task_ratio, return_raw=True
        )

        # Build training examples
        training_samples = []
        n_samples = len(data['obses'])

        for i in range(n_samples):
            sample = {
                'input': data['vlm_obses'][i],
                'rl_action': np.asarray(data['rl_actions'][i]),
                'vlm_action': np.asarray(data['vlm_actions'][i]),
                'return': float(data['returns'][i]),
                'reward': float(data['rewards'][i]),
                'task': data['task_names'][i],
                'obs': np.asarray(data['obses'][i], dtype=np.float32) / 255.0,
                'next_obs': np.asarray(data['next_obses'][i], dtype=np.float32) / 255.0,
                'not_done': float(data['not_dones'][i]),
            }
            training_samples.append(sample)

        return training_samples

    def save_to_disk(self, save_path):
        """Save the buffer to disk for later fine-tuning."""
        import pickle
        data = self.sample(n=len(self), return_raw=True)
        with open(save_path, 'wb') as f:
            pickle.dump(data, f)
        print(f"[VLMBatchSampler] Saved {len(data['obses'])} samples to {save_path}")

    def save_state(self, save_path):
        import pickle
        payload = {
            'env_name': self.env_name,
            'per_task_capacity': self.per_task_capacity,
            'batch_size': self.batch_size,
            'discount': self.discount,
            'current_task_id': self.current_task_id,
            'task_names': self.task_names,
            'task_buffers': self.task_buffers,
        }
        with open(save_path, 'wb') as f:
            pickle.dump(payload, f)
        print(f"[VLMBatchSampler] Saved full state to {save_path}")

    def load_from_disk(self, load_path, task_name):
        """Load data from disk into the specified task."""
        import pickle
        with open(load_path, 'rb') as f:
            data = pickle.load(f)

        self.add_task(task_name)
        buffer = self.task_buffers[self.current_task_id]

        n_samples = len(data['obses'])
        for i in range(n_samples):
            # Populate the buffer directly as add would
            idx = buffer['idx']
            np.copyto(buffer['obses_ft'][idx], data['obses'][i])
            np.copyto(buffer['next_obses_ft'][idx], data['next_obses'][i])
            buffer['vlm_obses_ft'].append(data['vlm_obses'][i])
            buffer['task_name_ft'].append(data['task_names'][i])
            buffer['rl_actions_ft'].append(data['rl_actions'][i])
            buffer['vlm_actions_ft'].append(data['vlm_actions'][i])
            buffer['rewards_ft'].append(data['rewards'][i])
            buffer['returns_ft'].append(data['returns'][i])
            buffer['not_done_ft'].append(data['not_dones'][i])

            buffer['idx'] = (idx + 1) % self.per_task_capacity
            buffer['size'] = min(buffer['size'] + 1, self.per_task_capacity)

        buffer['full'] = buffer['size'] >= self.per_task_capacity
        print(f"[VLMBatchSampler] Loaded {n_samples} samples to task {task_name}")

    def load_state(self, load_path):
        import pickle
        with open(load_path, 'rb') as f:
            payload = pickle.load(f)

        self.current_task_id = payload.get('current_task_id')
        self.task_names = payload.get('task_names', {})
        self.task_buffers = payload.get('task_buffers', OrderedDict())
        self.env_name = payload.get('env_name', getattr(self, 'env_name', ''))
        print(f"[VLMBatchSampler] Loaded full state from {load_path}, tasks={list(self.task_names.values())}")

    def __len__(self):
        """Total number of experiences."""
        return sum(buf['size'] for buf in self.task_buffers.values())

    def get_stats(self):
        """Return statistics."""
        stats = {}
        for task_id, buffer in self.task_buffers.items():
            task_name = self.task_names[task_id]
            returns = buffer['returns_ft'][:buffer['size']]
            stats[task_name] = {
                'size': buffer['size'],
                'mean_return': np.mean(returns) if len(returns) > 0 else 0,
                'max_return': np.max(returns) if len(returns) > 0 else 0,
            }
        return stats


class LazyFrames(object):
    def __init__(self, frames, extremely_lazy=True):
        self._frames = frames
        self._extremely_lazy = extremely_lazy
        self._out = None

    @property
    def frames(self):
        return self._frames

    def _force(self):
        if self._extremely_lazy:
            return np.concatenate(self._frames, axis=0)
        if self._out is None:
            self._out = np.concatenate(self._frames, axis=0)
            self._frames = None
        return self._out

    def __array__(self, dtype=None):
        out = self._force()
        if dtype is not None:
            out = out.astype(dtype)
        return out

    def __len__(self):
        if self._extremely_lazy:
            return len(self._frames)
        return len(self._force())

    def __getitem__(self, i):
        return self._force()[i]

    def count(self):
        if self.extremely_lazy:
            return len(self._frames)
        frames = self._force()
        return frames.shape[0] // 3

    def frame(self, i):
        return self._force()[i * 3:(i + 1) * 3]


def count_parameters(net, as_int=False):
    """Returns total number of params in a network"""
    count = sum(p.numel() for p in net.parameters())
    if as_int:
        return count
    return f'{count:,}'


class FrameStack_Carla(gym.Wrapper):
    def __init__(self, env, k):
        gym.Wrapper.__init__(self, env)
        self._k = k
        self._frames = deque([], maxlen=k)
        shp = env.observation_space.shape
        self.observation_space = gym.spaces.Box(
            low=0,
            high=1,
            shape=((shp[0] * k,) + shp[1:]),
            dtype=env.observation_space.dtype
        )
        self._max_episode_steps = env._max_episode_steps

    def reset(self):
        obs, info = self.env.reset()
        for _ in range(self._k):
            self._frames.append(obs)
        return self._get_obs(), info

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self._frames.append(obs)
        return self._get_obs(), reward, done, info

    def _get_obs(self):
        assert len(self._frames) == self._k
        return np.concatenate(list(self._frames), axis=0)


class FrameStack_Gym(gym.Wrapper):
    def __init__(self, env, k, image_size):
        gym.Wrapper.__init__(self, env)
        self._k = k
        self._frames = deque([], maxlen=k)
        self._max_episode_steps = env._max_episode_steps
        # print("shp:", env.observation_space.shape)
        env = ResizeObservation(env, shape=(image_size, image_size))
        shp = env.observation_space.shape
        # shp: (84, 84, 3)
        # print("shp:", shp)
        self.observation_space = gym.spaces.Box(
            low=0,
            high=1,
            shape=((shp[2] * k,) + shp[0:2]),
            dtype=env.observation_space.dtype
        )
        self.env = env
        # print("observation_space:", self.observation_space)

    def reset(self):
        obs = self.env.reset()
        obs = obs.transpose(2, 0, 1).copy()
        # print("obsx1:", obs.shape)
        for _ in range(self._k):
            self._frames.append(obs)
        return self._get_obs()

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        obs = obs.transpose(2, 0, 1).copy()
        # print("obsx2:", obs.shape)
        self._frames.append(obs)
        return self._get_obs(), reward, done, info

    def _get_obs(self):
        assert len(self._frames) == self._k
        return np.concatenate(list(self._frames), axis=0)


class FrameStack_Atari(gym.Wrapper):
    def __init__(self, env, k, image_size):
        gym.Wrapper.__init__(self, env)
        self._k = k
        self._frames = deque([], maxlen=k)
        # self._max_episode_steps = env._max_episode_steps
        env = ResizeObservation(env, shape=(image_size, image_size))
        shp = env.observation_space.shape
        # shp: (84, 84, 3)
        # print("shp:", shp)
        self.observation_space = gym.spaces.Box(
            low=0,
            high=1,
            shape=((shp[2] * k,) + shp[0:2]),
            dtype=env.observation_space.dtype
        )
        self.env = env
        # print("observation_space:", self.observation_space)

    def reset(self):
        obs = self.env.reset()
        obs = obs.transpose(2, 0, 1).copy()
        # print("obsx1:", obs.shape)
        for _ in range(self._k):
            self._frames.append(obs)
        return self._get_obs()

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        obs = obs.transpose(2, 0, 1).copy()
        # print("obsx2:", obs.shape)
        self._frames.append(obs)
        return self._get_obs(), reward, done, info

    def _get_obs(self):
        assert len(self._frames) == self._k
        return np.concatenate(list(self._frames), axis=0)


class FrameStack_DMC(gym.Wrapper):
    def __init__(self, env, k):
        gym.Wrapper.__init__(self, env)
        self._k = k
        self._frames = deque([], maxlen=k)
        shp = env.observation_space.shape
        self.observation_space = gym.spaces.Box(
            low=0,
            high=1,
            shape=((shp[0] * k,) + shp[1:]),
            dtype=env.observation_space.dtype
        )
        self._max_episode_steps = env._max_episode_steps

    def reset(self):
        obs = self.env.reset()
        for _ in range(self._k):
            self._frames.append(obs)
        return self._get_obs()

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self._frames.append(obs)
        return self._get_obs(), reward, done, info

    def _get_obs(self):
        assert len(self._frames) == self._k
        return np.concatenate(list(self._frames), axis=0)


def schedule(schdl, step):
    try:
        return float(schdl)
    except ValueError:
        match = re.match(r"linear\((.+),(.+),(.+)\)", schdl)
        if match:
            init, final, duration = [float(g) for g in match.groups()]
            mix = np.clip(step / duration, 0.0, 1.0)
            return (1.0 - mix) * init + mix * final
        match = re.match(r"step_linear\((.+),(.+),(.+),(.+),(.+)\)", schdl)
        if match:
            init, final1, duration1, final2, duration2 = [
                float(g) for g in match.groups()
            ]
            if step <= duration1:
                mix = np.clip(step / duration1, 0.0, 1.0)
                return (1.0 - mix) * init + mix * final1
            else:
                mix = np.clip((step - duration1) / duration2, 0.0, 1.0)
                return (1.0 - mix) * final1 + mix * final2
    raise NotImplementedError(schdl)

class ReplayBuffer(object):
    """Buffer to store environment transitions"""

    def __init__(self, obs_shape, action_shape, capacity, batch_size, device, image_size, pre_image_size=100,
                 prefill=True):
        self.capacity = capacity
        self.batch_size = batch_size
        self.device = device
        self.image_size = image_size
        self.pre_image_size = pre_image_size
        # self._obses = []
        # if prefill:
        #     self._obses = prefill_memory(self._obses, capacity, obs_shape)

        obs_dtype = np.float32 if len(obs_shape) == 1 else np.uint8
        self.obs_shape = obs_shape
        self.action_shape = action_shape
        self.obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.next_obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.empty((capacity, *action_shape), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.not_dones = np.empty((capacity, 1), dtype=np.float32)
        self.vlm_actions = np.empty((capacity, *action_shape), dtype=np.float32)
        self.real_dones = np.empty((capacity, 1), dtype=np.float32)  # for auxiliary task

        #
        self.aug_trans = nn.Sequential(
            nn.ReplicationPad2d(4),
            kornia.augmentation.RandomCrop((self.image_size, self.image_size)))
        #
        self.vlm_obses_ft = []
        self.rl_actions_ft = []
        self.rewards_ft = []
        self.returns_ft = []
        self.not_done_one_episode = []
        self.rewards_one_episode = []
        #
        self.idx = 0
        self.full = False
        self.sum_r = 0.0  # Sum of rewards in the queue
        self.sum_r2 = 0.  # Sum of squared rewards in the queue
        self.len = 0
        self.alpha = 1.5

    def __len__(self):
        return self.len

    def clear(self):
        """
        Reset the replay buffer to its initial empty state,
        as if no data has ever been added.
        """
        # Clear standard replay buffer fields

        # Clear storage arrays (assuming they are pre-allocated lists or arrays)
        # If using list-based buffers:
        obs_dtype = np.float32 if len(self.obs_shape) == 1 else np.uint8
        self.obses = np.empty((self.capacity, *self.obs_shape), dtype=obs_dtype)
        self.next_obses = np.empty((self.capacity, *self.obs_shape), dtype=obs_dtype)
        self.actions = np.empty((self.capacity, *self.action_shape), dtype=np.float32)
        self.rewards = np.empty((self.capacity, 1), dtype=np.float32)
        self.not_dones = np.empty((self.capacity, 1), dtype=np.float32)
        self.vlm_actions = np.empty((self.capacity, *self.action_shape), dtype=np.float32)
        self.real_dones = np.empty((self.capacity, 1), dtype=np.float32)  # for auxiliary task
        #

        #
        self.vlm_obses_ft.clear()
        self.rl_actions_ft.clear()
        self.rewards_ft.clear()
        self.returns_ft.clear()
        self.not_done_one_episode.clear()
        self.rewards_one_episode.clear()
        self.idx = 0
        self.full = False
        self.len = 0

    def draw_data_z_score(self, original_rewards, robust_indices, quantile, robust_scores, threshold,
                          res_dir="", ft_count=0):
        original_rewards = np.array(original_rewards)
        original_threshold = np.percentile(original_rewards, quantile)
        original_indices = np.where(original_rewards >= original_threshold)[0]

        """Plot the reward distribution and filtering results."""
        plt.figure(figsize=(15, 10))

        # 1. Compare the original reward distribution with selected points
        plt.subplot(2, 2, 1)
        sns.histplot(original_rewards, bins=50, color='skyblue', alpha=0.7, label='All Rewards')
        plt.axvline(np.percentile(original_rewards, quantile), color='purple', linestyle='--',
                    label='Top 10% Threshold')

        # Mark selected points
        plt.scatter(original_rewards[original_indices], np.zeros_like(original_rewards[original_indices]) + 5,
                    color='red', alpha=0.6, label='Raw Top-k', marker='^')
        plt.scatter(original_rewards[robust_indices], np.zeros_like(original_rewards[robust_indices]) + 2,
                    color='green', alpha=0.6, label='Z-score Adaptive', marker='o')

        plt.title('Original Reward Distribution with Selection Points')
        plt.xlabel('Reward Value')
        plt.ylabel('Count')
        plt.legend()

        # 2. Robust z-score distribution
        plt.subplot(2, 2, 2)
        sns.histplot(robust_scores, bins=50, color='salmon', alpha=0.7)
        plt.axvline(threshold, color='purple', linestyle='--', label='Adaptive Threshold')
        plt.title('Z-score Distribution')
        plt.xlabel('Z-score')
        plt.ylabel('Count')

        # 3. Compare rewards of selected samples
        plt.subplot(2, 2, 3)
        raw_selected = original_rewards[original_indices]
        robust_selected = original_rewards[robust_indices]

        plt.boxplot([raw_selected, robust_selected],
                    labels=['Raw Top-k', 'Z-score Adaptive'],
                    patch_artist=True,
                    boxprops=dict(facecolor='lightblue'),
                    medianprops=dict(color='red'))

        plt.title('Comparison of Selected Rewards')
        plt.ylabel('Reward Value')

        # Add statistics
        raw_len = len(raw_selected)
        robust_len = len(robust_selected)
        plt.text(1.5, 0.7, f'Raw Len: {raw_len:.2f}', transform=plt.gca().transAxes)
        plt.text(1.5, 0.9, f'Z-score Len: {robust_len:.2f}', transform=plt.gca().transAxes)

        # 4. Scatter plot of selected samples
        plt.subplot(2, 2, 4)
        plt.scatter(np.arange(len(raw_selected)), np.sort(raw_selected),
                    color='red', alpha=0.5, label='Raw')
        plt.scatter(np.arange(len(robust_selected)), np.sort(robust_selected),
                    color='green', alpha=0.5, label='Z-score')

        plt.title('Sorted Reward Values of Selected Samples')
        plt.xlabel('Sample Index (Sorted)')
        plt.ylabel('Reward Value')
        plt.legend()

        plt.tight_layout()
        save_path = res_dir + "/{}.png".format(ft_count)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    def entropy_to_alpha_sigmoid(self, x, k=10, input_range=(-1, 1), alpha_range=(1.5, 0.5)):
        """
        Map x in [input_min, input_max] nonlinearly to alpha in [low_alpha, high_alpha].

        Parameters:
            x: Input scalar or NumPy array, such as policy entropy
            k: sigmoid steepness (higher values give a steeper curve)
            input_range: Input range, default (0, 8)
            alpha_range: Target alpha range (high_alpha_when_low_input, low_alpha_when_high_input)

        Returns:
            alpha value
        """
        input_min, input_max = input_range
        high_alpha, low_alpha = alpha_range

        # 1. Normalize the input to [0, 1]
        normalized = (x - input_min) / (input_max - input_min)

        # 2. Optionally map [0, 1] to [-k/2, k/2] to center the sigmoid
        # The input midpoint then maps to the midpoint of the alpha range
        centered = normalized * k - k / 2

        # 3. Apply the sigmoid
        sig = 1 / (1 + np.exp(-centered))

        # 4. Reverse the mapping to the alpha range
        alpha = low_alpha + (high_alpha - low_alpha) * (1 - sig)

        return alpha

    def set_entropy(self, entropy):
        self.entropy = entropy.detach().cpu().numpy()

    def filter_top_experience(self, VLM_agent, RL_agent, L, step, seed, quantile=90, data_len=500, res_dir="",
                              ft_count=0):
        min_len = len(self.returns_ft)
        if len(self.rewards_ft) > min_len:
            self.rewards_ft = self.rewards_ft[:min_len]
        if len(self.vlm_obses_ft) > min_len:
            self.vlm_obses_ft = self.vlm_obses_ft[:min_len]
        if len(self.rl_actions_ft) > min_len:
            self.rl_actions_ft = self.rl_actions_ft[:min_len]
        #
        # print("len(self.rewards_ft):", len(self.rewards_ft))
        # print("len(returns_ft):", len(self.returns_ft))
        # Extract rewards
        # rewards_ft = self.rewards_ft
        value_ft = self.returns_ft
        all_data_len = len(value_ft)
        print("rewards_ft:", all_data_len)
        if len(value_ft) == 0:
            print("Warning: No rewards data to filter!")
            return

        # Compute robust z-scores
        median = np.median(value_ft)
        mad = median_abs_deviation(value_ft, scale='normal')
        z_scores = (value_ft - median) / (mad + 1e-8)

        # Dynamic threshold
        # threshold = np.percentile(z_scores, quantile)
        #
        # 1. alpha
        # self.alpha = self.alpha - ft_count * 0.2
        # self.alpha = self.adaptive_alpha(all_data_len)
        # entropy = RL_agent.entropy.detach().cpu().numpy()
        entropy = self.entropy
        # CarRacing: input_range=(0, 4)
        # walker_walk: input_range=(3, 8)
        # reacher_easy: input_range=(0, 2)
        # finger_spin: input_range=(0, 4)
        # carport_swingup: input_range=( )
        # cheetah_run: input_range=(0, 8)
        # ball_in_cup_catch: input_range=(0, 4)
        self.alpha = self.entropy_to_alpha_sigmoid(entropy, k=5, input_range=(0, 4), alpha_range=(1.0, 0.0))

        # 2. Compute the interquartile range (IQR) of z-scores
        q75, q25 = np.percentile(z_scores, [75, 25])
        iqr = q75 - q25

        # 3. Compute the dynamic threshold
        z_median = np.median(z_scores)
        threshold = z_median + self.alpha * iqr
        L.log('train_ad_mode/entropy', entropy, step)

        # Filter and return the data
        top_indices = np.where(z_scores >= threshold)[0]

        if len(top_indices) == 0:
            print("Warning: No samples passed threshold!")
            #
            threshold = np.percentile(z_scores, quantile)
            # Filter and return the data
            top_indices = np.where(z_scores >= threshold)[0]

        # visual
        # self.draw_data_z_score(value_ft, top_indices, quantile, z_scores, threshold, res_dir, ft_count)

        print("top_indices:", len(top_indices))
        # Keep the first 500 entries if top_indices contains more than 500
        if len(top_indices) > data_len:  # Limit training data size to avoid exhausting GPU memory
            #  Sort in descending order
            final_indices = top_indices[np.argsort(-z_scores[top_indices])][:data_len]
            # k_smallest = np.argpartition(-z_scores[top_indices], data_len)[:data_len]  # O(n)
            # final_indices = top_indices[k_smallest]
        else:
            final_indices = top_indices  # Use all samples
        #
        for index, i in enumerate(final_indices):
            # VLM_agent.save_fine_tuning_data(np.array(self.vlm_obses_ft[i]), self.rl_actions_ft[i], self.rewards_ft[i],
            #                                 seed)
            VLM_agent.save_fine_tuning_data(np.array(self.vlm_obses_ft[i]), self.rl_actions_ft[i], self.returns_ft[i],
                                            seed)

    def cal_return(self, discount):
        # Initialize the returns list
        returns = []
        future_return = 0.0
        # Iterate backward to compute returns
        for r, not_done in zip(reversed(self.rewards_one_episode), reversed(self.not_done_one_episode)):
            future_return = r + discount * future_return * not_done
            returns.insert(0, future_return)  # Prepend to the list

        self.not_done_one_episode.clear()
        self.rewards_one_episode.clear()

        # Concatenate returns by episode, keeping index t aligned with rewards_ft
        self.returns_ft.extend(returns)

    def get_stats(self, reward):
        if self.len == 0:
            return (reward - 0.0) / (1.0 + 1e-8)  # Initial default value
        mean = self.sum_r / self.len
        var = (self.sum_r2 / self.len) - mean ** 2
        std = np.sqrt(max(var, 1e-6))  # Prevent negative values

        # Compute reward z-scores and prioritize samples with high scores:
        reward_score = (reward - mean) / (std + 1e-8)

        return reward_score

    def reset_sum(self):
        self.sum_r = 0.0  # Sum of rewards in the queue
        self.sum_r2 = 0.  # Sum of squared rewards in the queue

    def reset_ft_data(self):
        self.vlm_obses_ft.clear()
        self.rl_actions_ft.clear()
        self.rewards_ft.clear()
        self.returns_ft.clear()

    def add(self, obs, RL_action, VLM_action, select_reward, reward, next_obs, done, vlm_obses):
        # obses = (obs, next_obs)
        # if self.idx >= len(self._obses):
        #     self._obses.append(obses)
        # else:
        #     self._obses[self.idx] = (obses)
        np.copyto(self.actions[self.idx], RL_action)
        np.copyto(self.rewards[self.idx], reward)
        np.copyto(self.not_dones[self.idx], not done)
        np.copyto(self.vlm_actions[self.idx], VLM_action)
        np.copyto(self.real_dones[self.idx], isinstance(done, int))  # "not done" is always True
        # Custom addition
        np.copyto(self.obses[self.idx], obs)
        np.copyto(self.next_obses[self.idx], next_obs)

        #
        self.vlm_obses_ft.append(vlm_obses)
        self.rl_actions_ft.append(RL_action)
        self.rewards_ft.append(reward)
        # Clear after each episode
        self.not_done_one_episode.append(not done)
        self.rewards_one_episode.append(select_reward)

        if self.len >= self.capacity:
            # Evict the oldest reward when the buffer is full
            old_r = reward
            self.sum_r -= old_r
            self.sum_r2 -= old_r ** 2
        else:
            self.len = self.len + 1

        # Store the new reward and update statistics
        self.sum_r += select_reward
        self.sum_r2 += select_reward ** 2

        #
        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0

    def _get_idxs(self, n=None):
        if n is None:
            n = self.batch_size
        return np.random.randint(
            0, self.capacity if self.full else self.idx, size=n
        )

    def _get_get_highest_reward_idxs(self, n=None):
        if n is None:
            n = self.batch_size

        # Determine the valid data range
        buffer_size = self.capacity if self.full else self.idx

        # Return an empty array if there are too few records
        if buffer_size == 0:
            return np.array([], dtype=np.int64)

        # Return all indices if fewer than one batch is available
        if buffer_size < n:
            return np.arange(buffer_size)

        # Get rewards from the valid range
        valid_rewards = self.rewards[:buffer_size].flatten()
        # print("n:", n)
        # print("valid_rewards:", len(valid_rewards))
        # Find the indices of the highest_n samples with the largest rewards
        # Use argpartition for an efficient partial sort
        highest_n = int(n * 0.5)
        # highest_n = int(n)
        # Use a full sort to find the indices of the top actual_n samples
        sorted_indices = np.argsort(valid_rewards)
        highest_indices = sorted_indices[-highest_n:]
        highest_indices = highest_indices.ravel()
        # print(indices)
        # Balance exploration and exploitation
        # Mix high-reward and random samples equally
        random_sample = np.random.randint(0, buffer_size, size=n - len(highest_indices))
        indices = np.concatenate([highest_indices, random_sample])
        # indices = highest_indices

        return indices

    def _encode_obses(self, idxs):
        obses, next_obses = [], []
        for i in idxs:
            obs, next_obs = self._obses[i]
            obses.append(np.array(obs, copy=False))
            next_obses.append(np.array(next_obs, copy=False))
        return np.array(obses), np.array(next_obses)

    def sample_soda(self, n=None):
        idxs = self._get_idxs(n)
        obs, _ = self._encode_obses(idxs)
        return torch.as_tensor(obs).to(self.device).float()

    def __sample__(self, n=None):
        idxs = self._get_idxs(n)
        # obs, next_obs = self._encode_obses(idxs)
        # obs = torch.as_tensor(obs).to(self.device).float()
        # next_obs = torch.as_tensor(next_obs).to(self.device).float()
        obs = torch.as_tensor(self.obses[idxs], device=self.device).float()
        next_obs = torch.as_tensor(self.next_obses[idxs], device=self.device).float()

        actions = torch.as_tensor(self.actions[idxs]).to(self.device)
        vlm_actions = torch.as_tensor(self.vlm_actions[idxs]).to(self.device)
        rewards = torch.as_tensor(self.rewards[idxs]).to(self.device)
        not_dones = torch.as_tensor(self.not_dones[idxs]).to(self.device)

        return obs, actions, vlm_actions, rewards, next_obs, not_dones

    def sample_curl(self, n=None):
        obs, actions, vlm_actions, rewards, next_obs, not_dones = self.__sample__(n=n)
        pos = augmentations.random_crop(obs.clone())
        obs = augmentations.random_crop(obs)
        next_obs = augmentations.random_crop(next_obs)

        return obs, actions, vlm_actions, rewards, next_obs, not_dones, pos

    def sample_drq(self, n=None, pad=4):
        obs, actions, vlm_actions, rewards, next_obs, not_dones = self.__sample__(n=n)
        obs_aug = obs.clone()
        next_obs_aug = next_obs.clone()

        obs = augmentations.random_shift(obs, pad)
        next_obs = augmentations.random_shift(next_obs, pad)
        obs_aug = augmentations.random_shift(obs_aug, pad)
        next_obs_aug = augmentations.random_shift(next_obs_aug, pad)

        # obs = self.aug_trans(obs)
        # next_obs = self.aug_trans(next_obs)
        # obs_aug = self.aug_trans(obs_aug)
        # next_obs_aug = self.aug_trans(next_obs_aug)

        return obs, actions, vlm_actions, rewards, next_obs, not_dones, obs_aug, next_obs_aug

    # def sample_svea(self, n=None, pad=4):
    #     return self.sample_drq(n=n, pad=pad)

    def sample_svea(self, n=None, pad=4):
        obs, actions, vlm_actions, rewards, next_obs, not_dones = self.__sample__(n=n)
        obs = augmentations.random_shift(obs, pad)

        return obs, actions, vlm_actions, rewards, next_obs, not_dones

    def sample_rad(self, aug_funcs, n=None):
        # obs, actions, vlm_actions, rewards, next_obs, not_dones = self.__sample__(n=n)
        #
        # # walker
        # # obses = augmentations.random_crop(obs)
        # # next_obses = augmentations.random_crop(next_obs)
        #
        # # thers
        # obses = augmentations.random_translate(obs)
        # next_obses = augmentations.random_translate(next_obs)
        #
        # # on used
        # # obs = augmentations.random_shift(obs, pad)
        # # next_obs = augmentations.random_shift(next_obs, pad)
        #
        # return obses, actions, vlm_actions, rewards, next_obses, not_dones

        idxs = self._get_idxs(n)
        obses = self.obses[idxs]
        next_obses = self.next_obses[idxs]
        if aug_funcs:
            for aug, func in aug_funcs.items():
                # apply crop and cutout first
                if 'crop' in aug or 'cutout' in aug:
                    obses = func(obses)
                    next_obses = func(next_obses)
                elif 'translate' in aug:
                    og_obses = center_crop_images(obses, self.pre_image_size)
                    og_next_obses = center_crop_images(next_obses, self.pre_image_size)
                    obses, rndm_idxs = func(og_obses, self.image_size, return_random_idxs=True)
                    next_obses = func(og_next_obses, self.image_size, **rndm_idxs)

        obses = torch.as_tensor(obses, device=self.device).float()
        next_obses = torch.as_tensor(next_obses, device=self.device).float()

        actions = torch.as_tensor(self.actions[idxs]).to(self.device)
        vlm_actions = torch.as_tensor(self.vlm_actions[idxs]).to(self.device)
        rewards = torch.as_tensor(self.rewards[idxs]).to(self.device)
        not_dones = torch.as_tensor(self.not_dones[idxs]).to(self.device)

        return obses, actions, vlm_actions, rewards, next_obses, not_dones

    def sample(self, n=None):
        obs, actions, vlm_actions, rewards, next_obs, not_dones = self.__sample__(n=n)
        obs = augmentations.random_crop(obs)
        next_obs = augmentations.random_crop(next_obs)

        return obs, actions, vlm_actions, rewards, next_obs, not_dones

    def sample_vlm(self, n=None, aug=False):
        obs, actions, vlm_actions, rewards, next_obs, not_dones = self.__sample__(n=n)
        if aug is True:
            # No effect in CARLA because the shapes already match
            obs = augmentations.random_crop(obs, size=self.image_size)
            next_obs = augmentations.random_crop(next_obs, size=self.image_size)

        return obs, actions, vlm_actions, rewards, next_obs, not_dones

    def sample_vlm_highest(self, n=None, aug=False):
        idxs = self._get_get_highest_reward_idxs(n)
        obs = torch.as_tensor(self.obses[idxs], device=self.device).float()
        next_obs = torch.as_tensor(self.next_obses[idxs], device=self.device).float()

        actions = torch.as_tensor(self.actions[idxs]).to(self.device)
        vlm_actions = torch.as_tensor(self.vlm_actions[idxs]).to(self.device)
        rewards = torch.as_tensor(self.rewards[idxs]).to(self.device)
        not_dones = torch.as_tensor(self.not_dones[idxs]).to(self.device)
        if aug is True:
            # No effect in CARLA because the shapes already match
            obs = augmentations.random_crop(obs, size=self.image_size)
            next_obs = augmentations.random_crop(next_obs, size=self.image_size)

        return obs, actions, vlm_actions, rewards, next_obs, not_dones

    def sample_no_aug(self, n=None):
        return self.__sample__(n=n)

    def sample_taco(self, n=None, multistep=3):
        if n is None:
            n = self.batch_size
        idxs = np.random.randint(
            0, self.capacity - (multistep - 1) if self.full else self.idx - (multistep - 1), size=n
        )

        # obs, next_obs = self._encode_obses(idxs)
        # obs = torch.as_tensor(obs).to(self.device).float()
        # next_obs = torch.as_tensor(next_obs).to(self.device).float()
        obs = torch.as_tensor(self.obses[idxs], device=self.device).float()
        next_obs = torch.as_tensor(self.next_obses[idxs], device=self.device).float()

        actions = torch.as_tensor(self.actions[idxs]).to(self.device)
        vlm_actions = torch.as_tensor(self.vlm_actions[idxs]).to(self.device)
        rewards = torch.as_tensor(self.rewards[idxs]).to(self.device)
        not_dones = torch.as_tensor(self.not_dones[idxs]).to(self.device)

        # Check idxs + multistep - 1
        r_next_obs = torch.as_tensor(self.next_obses[idxs + multistep - 1], device=self.device).float()

        action_seq = np.concatenate([self.actions[idxs + i][None, :] for i in range(multistep)])
        action_seq = torch.as_tensor(action_seq).to(self.device).float()
        action_seq = action_seq.permute(1, 0, 2)

        return obs, r_next_obs, actions, action_seq, vlm_actions, rewards, next_obs, not_dones

    def sample_spr(self):  # sample batch for auxiliary task
        self.jumps = 5
        self.auxiliary_task_batch_size = 64
        idxs = np.random.randint(0,
                                 self.capacity - self.jumps -
                                 1 if self.full else self.idx - self.jumps - 1,
                                 size=self.auxiliary_task_batch_size * 2)
        #  size=self.auxiliary_task_batch_size)
        idxs = idxs.reshape(-1, 1)
        step = np.arange(self.jumps + 1).reshape(1, -1)  # this is a range
        idxs = idxs + step

        real_dones = torch.as_tensor(self.real_dones[idxs], device=self.device)  # (B, jumps+1, 1)
        # we add this to avoid sampling the episode boundaries
        valid_idxs = torch.where((real_dones.mean(1) == 0).squeeze(-1))[0].cpu().numpy()
        idxs = idxs[valid_idxs]  # (B, jumps+1)
        idxs = idxs[:self.auxiliary_task_batch_size] if idxs.shape[0] >= self.auxiliary_task_batch_size else idxs

        obses = torch.as_tensor(self.obses[idxs], device=self.device).float()  # (B, jumps+1, 3*3=9, 100, 100)

        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)

        spr_samples = {
            'observation': obses.transpose(0, 1).unsqueeze(3),
            'action': actions.transpose(0, 1),
            'reward': rewards.transpose(0, 1),
        }
        return (*self.sample_aug(original_augment=False), spr_samples)

    def sample_aug(self, original_augment=False):
        idxs = np.random.randint(0, self.capacity if self.full else self.idx, size=self.batch_size)

        obses = torch.as_tensor(self.obses[idxs], device=self.device).float()
        next_obses = torch.as_tensor(self.next_obses[idxs], device=self.device).float()

        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        vlm_actions = torch.as_tensor(self.vlm_actions[idxs]).to(self.device)

        return obses, actions, vlm_actions, rewards, next_obses, not_dones
