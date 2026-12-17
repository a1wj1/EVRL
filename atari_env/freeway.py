from stable_baselines3.common.atari_wrappers import (  # isort:skip
    ClipRewardEnv,
    EpisodicLifeEnv,
    FireResetEnv,
    MaxAndSkipEnv,
    NoopResetEnv,
)
import gymnasium as gym
import numpy as np
import cv2
from collections import deque
import random

try:
    import ale_py
except ImportError:
    ale_py = None
else:
    if hasattr(gym, "register_envs"):
        gym.register_envs(ale_py)

def make_env(env_id, capture_video, run_name, mode=None, image_size=84, frame_stack=4):
    if ale_py is None:
        raise ImportError(
            "Atari envs under the ALE namespace require ale-py. "
            "Install it in the training environment with: "
            "pip install 'gymnasium[atari]' 'gymnasium[accept-rom-license]'"
        )

    registered_env_id = env_id if ":" in env_id else f"ale_py:{env_id}"
    if mode is None:
        env = gym.make(registered_env_id, render_mode="rgb_array")  # Enable RGB array rendering
    else:
        env = gym.make(registered_env_id, mode=mode, render_mode="rgb_array")  # Enable RGB array rendering
    if capture_video:
        env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = NoopResetEnv(env, noop_max=30)
    env = MaxAndSkipEnv(env, skip=4)
    env = EpisodicLifeEnv(env)
    if "FIRE" in env.unwrapped.get_action_meanings():
        env = FireResetEnv(env)
    env = ClipRewardEnv(env)

    env = gym.wrappers.ResizeObservation(env, (image_size, image_size))
    env = gym.wrappers.GrayScaleObservation(env)
    env = gym.wrappers.FrameStack(env, frame_stack)
    return env


class Atari_Freeway:
    # Direct creation needs no multiprocessing lock
    metadata = {}

    def __init__(
            self,
            task_names,
            run_name="",
            frame_stack=4,
            action_repeat=4,
            size=(84, 84),
            gray=True,  # Placeholder because Freeway-v5 already enforces grayscale
            noops=0,
            lives="unused",
            sticky=True,
            actions="needed",
            length=108000,
            resize="opencv",
            seed=None,
            switch_interval=10000,
            switch_mode="random",
            training_mode="sequential",
    ):
        # Validate arguments
        assert size == size, "Size must be square"
        assert lives in ("unused", "discount", "reset"), lives
        assert actions in ("all", "needed"), actions
        if actions != "needed":
            raise ValueError(
                "Atari_Freeway uses the three-action ALE minimal set "
                "[NOOP, UP, DOWN]; pass actions='needed'."
            )
        assert resize in ("opencv", "pillow"), resize
        assert switch_mode in ("random", "sequential", "round_robin"), switch_mode

        self.task_names = task_names
        self.switch_interval = switch_interval
        self.switch_mode = switch_mode
        self.run_name = run_name
        self.training_mode = training_mode
        self.frame_stack = frame_stack

        # Task parameters
        self._repeat = action_repeat
        self._size = size
        self._noops = noops
        self._lives = lives
        self._length = length
        self._random = np.random.RandomState(seed)

        # Environment dictionary and active task
        self.envs = {}
        self.current_task_idx = 0

        self.current_task_idx = 0
        if self.training_mode == "sequential":
            self._current_task_name = task_names
        else:
            self._current_task_name = task_names[0]

        # Create one environment per task
        if self.training_mode == "sequential":
            self._create_env(task_names, image_size=size[0], frame_stack=frame_stack)
        else:
            for task_name in task_names:
                self._create_env(task_name, image_size=size[0], frame_stack=frame_stack)

        # Initialize the active environment
        self._env = self.envs[self._current_task_name]

        # ALE initialization removed
        # self._ale = ... (no longer needed)

        # Track state
        self.total_steps = 0
        self.task_steps = 0
        self.task_history = deque(maxlen=100)

        # Get observation space details for the returned Dict
        obs_space = self._env.observation_space
        print("obs_space:", obs_space)
        # Freeway-v5 typically returns grayscale (84, 84) or color (84, 84, 3), depending on the wrapper
        # This wrapper enforces grayscale (84, 84, 1)
        self.reward_range = [-np.inf, np.inf]

        # Track whether the wrapped environment returns a Dict
        self._returns_dict = isinstance(obs_space, gym.spaces.Dict)

    def _create_env(self, task_name, image_size=84, frame_stack=4):
        """Create an environment for the specified task."""
        env_name = task_name
        if env_name == "james_bond":
            env_name = "jamesbond"

        env = make_env(
            "ALE/Freeway-v5",
            False,
            self.run_name,
            mode=int(env_name),
            image_size=image_size,
            frame_stack=frame_stack
        )
        self.envs[task_name] = env

    def _switch_task(self):
        """Switch to the next task."""
        old_task = self._current_task_name

        if self.switch_mode == "random":
            available_tasks = [t for t in self.task_names if t != self._current_task_name]
            self._current_task_name = random.choice(available_tasks) if available_tasks else self.task_names

        elif self.switch_mode == "sequential":
            self.current_task_idx = (self.current_task_idx + 1) % len(self.task_names)
            self._current_task_name = self.task_names[self.current_task_idx]

        elif self.switch_mode == "round_robin":
            least_visited = min(self.task_names, key=lambda x: self.task_history.count(x))
            self._current_task_name = least_visited

        # Update the active environment reference
        self._env = self.envs[self._current_task_name]

        # Reset the task step count
        self.task_steps = 0
        self.task_history.append(self._current_task_name)
        print(f"Switched task: {old_task} -> {self._current_task_name}")

    @property
    def observation_space(self):
        # Assume the make_env wrapper already resized the image
        # Usually (1, 84, 84) or a transposed (84, 84, 1) image
        # Return (1, 84, 84) for backward compatibility
        return gym.spaces.Box(0, 255, (self.frame_stack,) + self._size, np.uint8)

    @property
    def action_space(self):
        return self._env.action_space

    @property
    def current_task_name(self):
        return self._current_task_name

    def step(self, action):
        # Check for a task switch in Mix mode
        if self.training_mode == "mix" and self.task_steps >= self.switch_interval and not self._done:
            self._switch_task()
            # Reset the environment and return the first observation
            obs = self.reset()
            # Return (obs, 0, False, info) on reset
            # Follow the Gym interface
            return obs, 0.0, False, {}

        # Execute the action
        total_reward = 0.0
        is_terminal = False
        is_last = False

        # Use argmax if the action is a probability distribution
        if hasattr(action, 'shape') and len(action.shape) >= 1:
            action = np.argmax(action)

        # Action Repeat
        for _ in range(self._repeat):
            # Call env.step directly
            # Gym 0.26+ returns (obs, reward, terminated, truncated, info)
            obs, reward, terminated, truncated, info = self._env.step(action)
            total_reward += reward
            self.total_steps += 1
            self.task_steps += 1

            # Optional life tracking
            if self._lives != "unused":
                # Determine life loss from the environment
                # Without ALE, rely on info or terminated for life status
                # Treat termination as loss of life
                if terminated:
                    is_terminal = True
                    break
            else:
                if terminated or truncated:
                    is_last = True
                    break

        # Process observations
        # make_env already applies Resize and GrayScale, so only convert to Dict format
        if len(obs.shape) == 2:  # (H, W)
            obs = obs[:, :, None]  # (H, W, 1)
        # Convert to (C, H, W)
        # obs = np.transpose(obs, (2, 0, 1))

        obs = np.array(obs)
        # Build the observation dictionary
        obs_dict = {
            "image": obs.astype(np.uint8),
            "is_terminal": is_terminal,
            "is_first": False,
            "task_name": self._current_task_name,
            "task_id": self.task_names.index(self._current_task_name)
        }

        # Reset on life loss if enabled
        if self._lives == "reset" and is_terminal:
            is_last = True

        return obs_dict, total_reward, is_last, info

    def render(self, mode='rgb_array', height=280, width=280):
        """
        Render the current environment state
        """
        image = self._env.render()
        resized_image = cv2.resize(
            image,
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )
        return resized_image


    def reset(self):
        # Reset the environment
        # (4, 100, 100)
        obs, _ = self._env.reset()
        # Handle optional no-op actions
        if self._noops > 0:
            noops = self._random.randint(1, self._noops + 1)
            for _ in range(noops):
                obs, _, terminated, truncated, _ = self._env.step(0)
                if terminated or truncated:
                    obs, _ = self._env.reset()
                    break

        # Format observations as in step
        if len(obs.shape) == 2:
            obs = obs[:, :, None]
        # obs = np.transpose(obs, (0, 1, 2))
        obs = np.array(obs)
        obs_dict = {
            "image": obs.astype(np.uint8),
            "is_terminal": False,
            "is_first": True,
            "task_name": self._current_task_name,
            "task_id": self.task_names.index(self._current_task_name)
        }

        # Reset step counts
        self._done = False
        self.task_steps = 0

        return obs_dict

    def close(self):
        for env in self.envs.values():
            env.close()

    def get_task_info(self):
        return {
            "current_task": self._current_task_name,
            "task_id": self.task_names.index(self._current_task_name),
            "total_tasks": len(self.task_names),
            "task_steps": self.task_steps,
            "total_steps": self.total_steps,
            "switch_interval": self.switch_interval,
            "switch_mode": self.switch_mode
        }
