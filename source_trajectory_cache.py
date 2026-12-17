"""Persist the source fine-tuning trajectories between CARLA runs."""

import json
import os
import shutil
import tempfile
import zipfile

import numpy as np


VERSION = 1
FIELDS = ("obses_ft", "next_obses_ft", "vlm_obses_ft", "rl_actions_ft",
          "vlm_actions_ft", "rewards_ft", "returns_ft", "not_done_ft", "task_name_ft")


def source_cache_metadata(args, obs_shape, action_shape):
    policies = []
    for task, directory in zip(args.source_tasks, args.source_policy_dirs):
        paths = []
        for kind in ("actor", "critic"):
            path = os.path.join(directory, f"{kind}_best_{task}.pt")
            if os.path.isfile(path):
                stat = os.stat(path)
                paths.append([os.path.abspath(path), stat.st_size, stat.st_mtime_ns])
            else:
                paths.append([os.path.abspath(path), None, None])
        policies.append([task, paths])
    return {
        "version": VERSION, "tasks": list(args.source_tasks), "seed": args.seed,
        "steps_per_task": args.source_steps_per_task,
        "vlm_start_steps": args.source_vlm_start_steps,
        "ft_tail_steps": args.source_ft_tail_steps, "discount": args.discount,
        "weather": args.source_weather_preset, "img_source": args.img_source,
        "resource_files": args.resource_files, "total_frames": args.total_frames,
        "image_size": args.image_size, "frame_stack": args.frame_stack,
        "action_repeat": args.action_repeat, "obs_shape": list(obs_shape),
        "action_shape": list(action_shape), "policies": policies,
    }


def _checkpoint_names(tasks):
    return [f"{kind}_{checkpoint}_{task}.pt" for task in tasks
            for checkpoint in ("best", "latest") for kind in ("actor", "critic")]


def load_source_trajectory_cache(directory, metadata, replay_buffer, model_dir):
    if not directory:
        return False
    manifest_path = os.path.join(directory, "manifest.json")
    data_path = os.path.join(directory, "trajectories.npz")
    if not os.path.isfile(manifest_path) or not os.path.isfile(data_path):
        return False
    try:
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("metadata") != metadata:
            print(f"Source trajectory cache parameters changed: {directory}")
            return False
        names = _checkpoint_names(metadata["tasks"])
        if any(not os.path.isfile(os.path.join(directory, "model", name)) for name in names):
            raise ValueError("source policy checkpoint missing")
        with np.load(data_path, allow_pickle=False) as data:
            if any(field not in data for field in FIELDS):
                raise ValueError("trajectory field missing")
            arrays = {field: data[field] for field in FIELDS}
        count = len(arrays["returns_ft"])
        if count == 0 or count > replay_buffer.capacity or any(len(value) != count for value in arrays.values()):
            raise ValueError("trajectory lengths are invalid")
        if set(arrays["task_name_ft"].tolist()) != set(metadata["tasks"]):
            raise ValueError("source task set differs")
        if arrays["obses_ft"].shape[1:] != tuple(metadata["obs_shape"]):
            raise ValueError("observation shape differs")
        if arrays["next_obses_ft"].shape != arrays["obses_ft"].shape:
            raise ValueError("next observation shape differs")
        action_shape = tuple(metadata["action_shape"])
        if (arrays["rl_actions_ft"].shape[1:] != action_shape
                or arrays["vlm_actions_ft"].shape[1:] != action_shape):
            raise ValueError("action shape differs")
        for name in names:
            shutil.copyfile(os.path.join(directory, "model", name), os.path.join(model_dir, name))
        replay_buffer.obses_ft[:count] = arrays["obses_ft"]
        replay_buffer.next_obses_ft[:count] = arrays["next_obses_ft"]
        replay_buffer.vlm_obses_ft = list(arrays["vlm_obses_ft"])
        replay_buffer.rl_actions_ft = list(arrays["rl_actions_ft"])
        replay_buffer.vlm_actions_ft = list(arrays["vlm_actions_ft"])
        replay_buffer.rewards_ft = arrays["rewards_ft"].tolist()
        replay_buffer.returns_ft = arrays["returns_ft"].tolist()
        replay_buffer.not_done_ft = arrays["not_done_ft"].tolist()
        replay_buffer.task_name_ft = arrays["task_name_ft"].tolist()
        replay_buffer.ft_idx = count
        replay_buffer.ft_full = count >= replay_buffer.capacity
        replay_buffer.idx = count % replay_buffer.capacity
        replay_buffer.full = count == replay_buffer.capacity
        print(f"Source trajectory cache loaded: {count} transitions from {directory}")
        return True
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
        print(f"Source trajectory cache unusable ({exc}); collecting again: {directory}")
        return False


def save_source_trajectory_cache(directory, metadata, replay_buffer, model_dir):
    if not directory:
        return
    count = len(replay_buffer.returns_ft)
    if count == 0 or count > replay_buffer.capacity:
        raise ValueError("No complete source fine-tuning trajectories to cache")
    arrays = {
        "obses_ft": replay_buffer.obses_ft[:count],
        "next_obses_ft": replay_buffer.next_obses_ft[:count],
        "vlm_obses_ft": np.asarray(replay_buffer.vlm_obses_ft),
        "rl_actions_ft": np.asarray(replay_buffer.rl_actions_ft),
        "vlm_actions_ft": np.asarray(replay_buffer.vlm_actions_ft),
        "rewards_ft": np.asarray(replay_buffer.rewards_ft),
        "returns_ft": np.asarray(replay_buffer.returns_ft),
        "not_done_ft": np.asarray(replay_buffer.not_done_ft),
        "task_name_ft": np.asarray(replay_buffer.task_name_ft),
    }
    if any(len(value) != count for value in arrays.values()):
        raise ValueError("Source trajectory lengths differ; cache was not saved")
    names = _checkpoint_names(metadata["tasks"])
    for name in names:
        if not os.path.isfile(os.path.join(model_dir, name)):
            raise FileNotFoundError(os.path.join(model_dir, name))
    parent = os.path.dirname(os.path.abspath(directory))
    os.makedirs(parent, exist_ok=True)
    staging = tempfile.mkdtemp(prefix="source_trajectory_", dir=parent)
    try:
        np.savez_compressed(os.path.join(staging, "trajectories.npz"), **arrays)
        os.makedirs(os.path.join(staging, "model"))
        for name in names:
            shutil.copyfile(os.path.join(model_dir, name), os.path.join(staging, "model", name))
        with open(os.path.join(staging, "manifest.json"), "w", encoding="utf-8") as handle:
            json.dump({"metadata": metadata, "transitions": count}, handle, indent=2)
        backup = None
        if os.path.lexists(directory):
            if os.path.islink(directory):
                raise ValueError(f"Refusing to replace a symlinked cache directory: {directory}")
            if not os.path.isfile(os.path.join(directory, "manifest.json")):
                if os.path.isdir(directory) and not os.listdir(directory):
                    os.rmdir(directory)
                else:
                    raise ValueError(f"Refusing to replace an unrelated cache directory: {directory}")
            if os.path.lexists(directory):
                backup = tempfile.mkdtemp(prefix="source_trajectory_old_", dir=parent)
                os.rmdir(backup)
                os.replace(directory, backup)
        try:
            os.replace(staging, directory)
        except OSError:
            if backup is not None:
                os.replace(backup, directory)
            raise
        if backup is not None:
            shutil.rmtree(backup)
        print(f"Source trajectory cache saved: {count} transitions to {directory}")
    finally:
        if os.path.exists(staging):
            shutil.rmtree(staging)
