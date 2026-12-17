import gym
import numpy as np
import cv2
import gym.envs.atari
from collections import deque
import random


class Atari:
    LOCK = None
    metadata = {}

    def __init__(
            self,
            task_names,  # Accept a list of tasks
            action_repeat=4,
            size=(84, 84),
            gray=True,
            noops=0,
            lives="unused",
            sticky=True,
            actions="all",
            length=108000,
            resize="opencv",
            seed=None,
            switch_interval=10000,  # Steps between task switches
            switch_mode="random",  # Switching mode: "random", "sequential" or "round_robin"
    ):
        assert size[0] == size[1]
        assert lives in ("unused", "discount", "reset"), lives
        assert actions in ("all", "needed"), actions
        assert resize in ("opencv", "pillow"), resize
        assert switch_mode in ("random", "sequential", "round_robin"), switch_mode

        if self.LOCK is None:
            import multiprocessing as mp
            mp = mp.get_context("spawn")
            self.LOCK = mp.Lock()

        self._resize = resize
        if self._resize == "opencv":
            import cv2
            self._cv2 = cv2
        if self._resize == "pillow":
            from PIL import Image
            self._image = Image

        self.task_names = task_names
        self.switch_interval = switch_interval
        self.switch_mode = switch_mode

        # Task parameters
        self._repeat = action_repeat
        self._size = size
        self._gray = gray
        self._noops = noops
        self._lives = lives
        self._sticky = sticky
        self._length = length
        self._random = np.random.RandomState(seed)
        self._actions = actions

        # Create environments for all tasks
        self.envs = {}
        self.current_task_idx = 0
        self._current_task_name = task_names[0]
        self.total_steps = 0
        self.task_steps = 0

        # Task switch history
        self.task_history = deque(maxlen=100)

        # Create one environment per task
        for task_name in task_names:
            self._create_env(task_name)

        # Set the active environment
        self._env = self.envs[self._current_task_name]
        self._ale = self._env.unwrapped.ale

        # Initialize the buffer
        shape = self._env.observation_space.shape
        self._buffer = [np.zeros(shape, np.uint8) for _ in range(2)]
        self._last_lives = None
        self._done = True
        self._step = 0

        self.reward_range = [-np.inf, np.inf]

    def _create_env(self, task_name):
        """Create an environment for the specified task."""
        env_name = task_name
        if env_name == "james_bond":
            env_name = "jamesbond"

        with self.LOCK:
            env = gym.envs.atari.AtariEnv(
                game=env_name,
                obs_type="image",
                frameskip=1,
                repeat_action_probability=0.25 if self._sticky else 0.0,
                full_action_space=(self._actions == "all"),
            )
        self.envs[task_name] = env

    def _switch_task(self):
        """Switch to the next task."""
        old_task = self._current_task_name

        if self.switch_mode == "random":
            # Select a random task without immediately repeating the current one
            available_tasks = [t for t in self.task_names if t != self._current_task_name]
            if available_tasks:
                self._current_task_name = random.choice(available_tasks)
            else:
                self._current_task_name = self.task_names[0]

        elif self.switch_mode == "sequential":
            # Switch sequentially
            self.current_task_idx = (self.current_task_idx + 1) % len(self.task_names)
            self._current_task_name = self.task_names[self.current_task_idx]

        elif self.switch_mode == "round_robin":
            # Use round-robin scheduling to visit tasks equally often
            least_visited = min(self.task_names, key=lambda x: self.task_history.count(x))
            self._current_task_name = least_visited

        # Update the active environment
        self._env = self.envs[self._current_task_name]
        self._ale = self._env.unwrapped.ale

        # Reset the task step counter
        self.task_steps = 0

        # Record the task switch
        self.task_history.append(self._current_task_name)

        print(f"Switched task: {old_task} -> {self._current_task_name}")

    @property
    def observation_space(self):
        img_shape = ((1,) if self._gray else (3,)) + self._size
        return gym.spaces.Box(0, 255, img_shape, np.uint8)

    @property
    def action_space(self):
        space = self._env.action_space
        space.discrete = True
        return space

    @property
    def current_task_name(self):
        return self._current_task_name

    def step(self, action):
        # Check whether to switch tasks
        if self.task_steps >= self.switch_interval and not self._done:
            self._switch_task()
            # Reset the new task environment
            self.reset()
            # Return the first observation after reset
            obs, reward, is_terminal, info = self._obs(0.0, is_first=True)
            return obs, reward, False, info  # is_last=False because a new episode starts here

        total = 0.0
        dead = False

        if len(action.shape) >= 1:
            action = np.argmax(action)

        for repeat in range(self._repeat):
            _, reward, over, info = self._env.step(action)
            self._step += 1
            self.total_steps += 1
            self.task_steps += 1
            total += reward

            if repeat == self._repeat - 2:
                self._screen(self._buffer[1])
            if over:
                break
            if self._lives != "unused":
                current = self._ale.lives()
                if current < self._last_lives:
                    dead = True
                    self._last_lives = current
                    break

        if not self._repeat:
            self._buffer[1][:] = self._buffer[0][:]

        self._screen(self._buffer[0])
        self._done = over or (self._length and self._step >= self._length)

        return self._obs(
            total,
            is_last=self._done or (dead and self._lives == "reset"),
            is_terminal=dead or over,
        )

    def reset(self):
        self._env.reset()

        if self._noops:
            for _ in range(self._random.randint(self._noops)):
                _, _, dead, _ = self._env.step(0)
                if dead:
                    self._env.reset()

        self._last_lives = self._ale.lives()
        self._screen(self._buffer[0])
        self._buffer[1].fill(0)

        self._done = False
        self._step = 0

        # Add task information to obs
        obs, reward, is_terminal, _ = self._obs(0.0, is_first=True)
        obs["task_name"] = self._current_task_name
        obs["task_id"] = self.task_names.index(self._current_task_name)

        return obs

    def _obs(self, reward, is_first=False, is_last=False, is_terminal=False):
        np.maximum(self._buffer[0], self._buffer[1], out=self._buffer[0])
        image = self._buffer[0]

        if image.shape[:2] != self._size:
            if self._resize == "opencv":
                image = self._cv2.resize(
                    image, self._size, interpolation=self._cv2.INTER_AREA
                )
            if self._resize == "pillow":
                image = self._image.fromarray(image)
                image = image.resize(self._size, self._image.NEAREST)
                image = np.array(image)

        if self._gray:
            weights = [0.299, 0.587, 1 - (0.299 + 0.587)]
            image = np.tensordot(image, weights, (-1, 0)).astype(image.dtype)
            image = image[:, :, None]

        # Transpose the image from (H, W, C) to (C, H, W)
        image = np.transpose(image, (2, 0, 1))

        obs_dict = {
            "image": image,
            "is_terminal": is_terminal,
            "is_first": is_first,
            "task_name": self._current_task_name,
            "task_id": self.task_names.index(self._current_task_name)
        }

        return (obs_dict, reward, is_last, {})

    def _screen(self, array):
        self._ale.getScreenRGB2(array)

    def close(self):
        for env in self.envs.values():
            env.close()

    def render(self, mode='rgb_array', height=280, width=280):
        """
        Render the current environment state
        """
        image = self._env.render(mode=mode)
        resized_image = cv2.resize(
            image,
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )
        return resized_image

    def get_task_info(self):
        """Get current task information."""
        return {
            "current_task": self._current_task_name,
            "task_id": self.task_names.index(self._current_task_name),
            "total_tasks": len(self.task_names),
            "task_steps": self.task_steps,
            "total_steps": self.total_steps,
            "switch_interval": self.switch_interval,
            "switch_mode": self.switch_mode
        }

    def set_switch_interval(self, interval):
        """Set the switching interval at runtime."""
        self.switch_interval = interval

    def set_switch_mode(self, mode):
        """Set the switching mode at runtime."""
        assert mode in ("random", "sequential", "round_robin")
        self.switch_mode = mode