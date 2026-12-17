from gym import core, spaces
from dm_control import suite
from dm_env import specs
import numpy as np


def _spec_to_box(spec):
    def extract_min_max(s):
        assert s.dtype == np.float64 or s.dtype == np.float32
        dim = np.int(np.prod(s.shape))
        if type(s) == specs.Array:
            bound = np.inf * np.ones(dim, dtype=np.float32)
            return -bound, bound
        elif type(s) == specs.BoundedArray:
            zeros = np.zeros(dim, dtype=np.float32)
            return s.minimum + zeros, s.maximum + zeros

    mins, maxs = [], []
    for s in spec:
        mn, mx = extract_min_max(s)
        mins.append(mn)
        maxs.append(mx)
    low = np.concatenate(mins, axis=0)
    high = np.concatenate(maxs, axis=0)
    assert low.shape == high.shape
    return spaces.Box(low, high, dtype=np.float32)


def _flatten_obs(obs):
    obs_pieces = []
    for v in obs.values():
        flat = np.array([v]) if np.isscalar(v) else v.ravel()
        obs_pieces.append(flat)
    return np.concatenate(obs_pieces, axis=0)


# class DMCWrapper(core.Env):
#     def __init__(
#         self,
#         domain_name,
#         task_name,
#         task_kwargs=None,
#         visualize_reward={},
#         from_pixels=False,
#         height=84,
#         width=84,
#         camera_id=0,
#         frame_skip=1,
#         is_distracting_cs=None,
#         distracting_cs_intensity=None,
#         background_dataset_paths=None,
#         environment_kwargs=None,
#         setting_kwargs=None,
#         channels_first=True
#     ):
#         assert 'random' in task_kwargs, 'please specify a seed, for deterministic behaviour'
#         self._domain_name = domain_name
#         self._task_name = task_name
#         self._from_pixels = from_pixels
#         self._height = height
#         self._width = width
#         self._camera_id = camera_id
#         self._frame_skip = frame_skip
#         self._is_distracting_cs = is_distracting_cs
#         self._distracting_cs_intensity = distracting_cs_intensity
#         self._background_dataset_paths = background_dataset_paths
#         self._channels_first = channels_first
#
#         if domain_name == 'manipulator':
#             task_name = ["bring_ball", "insert_ball", "bring_peg", "insert_peg"]
#         elif domain_name == 'walker':
#             task_name = ["walk", "stand", "run"]
#         elif domain_name == 'quadruped':
#             task_name = ["walk", "run", "escape", "fetch"]
#
#         # create task
#         if is_distracting_cs:
#             from dmc_env.distracting_control import suite as dc_suite
#             self._env = dc_suite.load(
#                 domain_name,
#                 task_name,
#                 task_kwargs=task_kwargs,
#                 visualize_reward=visualize_reward,
#                 environment_kwargs=environment_kwargs,
#                 difficulty=distracting_cs_intensity,
#                 dynamic=True,
#                 background_dataset_paths=background_dataset_paths
#             )
#         else:
#             from dm_control import suite as dm_suite
#             self._env = dm_suite.load(
#                 domain_name=domain_name,
#                 task_name=task_name,
#                 task_kwargs=task_kwargs,
#                 visualize_reward=visualize_reward,
#                 environment_kwargs=environment_kwargs,
#                 # setting_kwargs=setting_kwargs
#             )
#
#         # true and normalized action spaces
#         self._true_action_space = _spec_to_box([self._env.action_spec()])
#         self._norm_action_space = spaces.Box(
#             low=-1.0,
#             high=1.0,
#             shape=self._true_action_space.shape,
#             dtype=np.float32
#         )
#
#         # create observation space
#         if from_pixels:
#             shape = [3, height, width] if channels_first else [height, width, 3]
#             self._observation_space = spaces.Box(
#                 low=0, high=255, shape=shape, dtype=np.uint8
#             )
#         else:
#             self._observation_space = _spec_to_box(
#                 self._env.observation_spec().values()
#             )
#
#         self.current_state = None
#
#         #
#         self.task_name = task_name
#
#         # set seed
#         self.seed(seed=task_kwargs.get('random', 1))
#
#     def __getattr__(self, name):
#         return getattr(self._env, name)
#
#     def _get_obs(self, time_step):
#         if self._from_pixels:
#             obs = self.render(
#                 height=self._height,
#                 width=self._width,
#                 camera_id=self._camera_id
#             )
#             if self._channels_first:
#                 obs = obs.transpose(2, 0, 1).copy()
#         else:
#             obs = _flatten_obs(time_step.observation)
#         return obs
#
#     def _convert_action(self, action):
#         action = action.astype(np.float64)
#         true_delta = self._true_action_space.high - self._true_action_space.low
#         norm_delta = self._norm_action_space.high - self._norm_action_space.low
#         action = (action - self._norm_action_space.low) / norm_delta
#         action = action * true_delta + self._true_action_space.low
#         action = action.astype(np.float32)
#         return action
#
#     @property
#     def observation_space(self):
#         return self._observation_space
#
#     @property
#     def state_space(self):
#         return self._state_space
#
#     @property
#     def action_space(self):
#         return self._norm_action_space
#
#     def seed(self, seed):
#         self._true_action_space.seed(seed)
#         self._norm_action_space.seed(seed)
#         self._observation_space.seed(seed)
#
#     def step(self, action):
#         assert self._norm_action_space.contains(action), f'received invalid action "{action}" (in norm space)'
#         action = self._convert_action(action)
#         assert self._true_action_space.contains(action), f'received invalid action "{action}" (in true space)'
#         reward = 0
#         extra = {'internal_state': self._env.physics.get_state().copy()}
#
#         for _ in range(self._frame_skip):
#             time_step = self._env.step(action)
#             reward += time_step.reward or 0
#             done = time_step.last()
#             if done:
#                 break
#         obs = self._get_obs(time_step)
#         self.current_state = _flatten_obs(time_step.observation)
#         extra['discount'] = time_step.discount
#         return obs, reward, done, extra
#
#     def reset(self):
#         time_step = self._env.reset()
#         self.current_state = _flatten_obs(time_step.observation)
#         obs = self._get_obs(time_step)
#         return obs
#
#     def render(self, mode='rgb_array', height=None, width=None, camera_id=0):
#         assert mode == 'rgb_array', 'only support rgb_array mode, given %s' % mode
#         height = height or self._height
#         width = width or self._width
#         camera_id = camera_id or self._camera_id
#         return self._env.physics.render(
#             height=height, width=width, camera_id=camera_id
#         )

class DMCWrapper(core.Env):
    def __init__(
            self,
            domain_name,
            task_name,  # A task name or list of task names
            task_kwargs=None,
            visualize_reward={},
            from_pixels=False,
            height=84,
            width=84,
            camera_id=0,
            frame_skip=1,
            is_distracting_cs=None,
            distracting_cs_intensity=None,
            background_dataset_paths=None,
            environment_kwargs=None,
            setting_kwargs=None,
            channels_first=True,
            # Multi-task parameters
            multi_task=False,
            task_switch_interval=2000,  # Steps between task switches
            cycle_tasks=True  # Whether to cycle through tasks
    ):
        assert 'random' in task_kwargs, 'please specify a seed, for deterministic behaviour'
        self._domain_name = domain_name
        self._from_pixels = from_pixels
        self._height = height
        self._width = width
        self._camera_id = camera_id
        self._frame_skip = frame_skip
        self._is_distracting_cs = is_distracting_cs
        self._distracting_cs_intensity = distracting_cs_intensity
        self._background_dataset_paths = background_dataset_paths
        self._channels_first = channels_first

        # Multi-task configuration
        self.multi_task = multi_task
        self.task_switch_interval = task_switch_interval
        self.cycle_tasks = cycle_tasks
        self.total_steps = 0
        self.current_task_index = 0

        # Process task names
        if isinstance(task_name, list):
            self.task_names = task_name
        else:
            self.task_names = [task_name]

        # Build the task environment dictionary
        self._envs = {}
        self._create_environments(domain_name, task_kwargs, visualize_reward,
                                  environment_kwargs, setting_kwargs)

        # Set the active environment
        self._current_task_name = self.task_names[0]
        self._env = self._envs[self._current_task_name]

        # true and normalized action spaces
        self._true_action_space = _spec_to_box([self._env.action_spec()])
        self._norm_action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=self._true_action_space.shape,
            dtype=np.float32
        )

        # create observation space
        if from_pixels:
            shape = [3, height, width] if channels_first else [height, width, 3]
            self._observation_space = spaces.Box(
                low=0, high=255, shape=shape, dtype=np.uint8
            )
        else:
            self._observation_space = _spec_to_box(
                self._env.observation_spec().values()
            )

        self.current_state = None

        # set seed
        self.seed(seed=task_kwargs.get('random', 1))

    def _create_environments(self, domain_name, task_kwargs, visualize_reward,
                             environment_kwargs, setting_kwargs):
        """Create an environment for each task."""
        for task in self.task_names:
            if self._is_distracting_cs:
                from dmc_env.distracting_control import suite as dc_suite
                env = dc_suite.load(
                    domain_name,
                    task,
                    task_kwargs=task_kwargs,
                    visualize_reward=visualize_reward,
                    environment_kwargs=environment_kwargs,
                    difficulty=self._distracting_cs_intensity,
                    dynamic=True,
                    background_dataset_paths=self._background_dataset_paths
                )
            else:
                from dm_control import suite as dm_suite
                env = dm_suite.load(
                    domain_name=domain_name,
                    task_name=task,
                    task_kwargs=task_kwargs,
                    visualize_reward=visualize_reward,
                    environment_kwargs=environment_kwargs,
                )
            self._envs[task] = env

    def __getattr__(self, name):
        return getattr(self._env, name)

    def _get_obs(self, time_step):
        if self._from_pixels:
            obs = self.render(
                height=self._height,
                width=self._width,
                camera_id=self._camera_id
            )
            if self._channels_first:
                obs = obs.transpose(2, 0, 1).copy()
        else:
            obs = _flatten_obs(time_step.observation)
        return obs

    def _convert_action(self, action):
        action = action.astype(np.float64)
        true_delta = self._true_action_space.high - self._true_action_space.low
        norm_delta = self._norm_action_space.high - self._norm_action_space.low
        action = (action - self._norm_action_space.low) / norm_delta
        action = action * true_delta + self._true_action_space.low
        action = action.astype(np.float32)
        return action

    @property
    def observation_space(self):
        return self._observation_space

    @property
    def state_space(self):
        return self._state_space

    @property
    def action_space(self):
        return self._norm_action_space

    @property
    def current_task_name(self):
        return self._current_task_name

    @property
    def current_task_id(self):
        return self.task_names.index(self._current_task_name)

    def get_all_task_names(self):
        return self.task_names.copy()

    def seed(self, seed):
        self._true_action_space.seed(seed)
        self._norm_action_space.seed(seed)
        self._observation_space.seed(seed)

    def step(self, action):
        assert self._norm_action_space.contains(action), f'received invalid action "{action}" (in norm space)'
        action = self._convert_action(action)
        assert self._true_action_space.contains(action), f'received invalid action "{action}" (in true space)'
        reward = 0
        extra = {'internal_state': self._env.physics.get_state().copy()}

        for _ in range(self._frame_skip):
            time_step = self._env.step(action)
            reward += time_step.reward or 0
            done = time_step.last()
            if done:
                break
        obs = self._get_obs(time_step)
        self.current_state = _flatten_obs(time_step.observation)
        extra['discount'] = time_step.discount
        extra['task_name'] = self._current_task_name
        extra['task_id'] = self.current_task_id

        # Update the step counter
        self.total_steps += 1

        return obs, reward, done, extra

    def reset(self):
        """Reset the environment, optionally to a specified task."""

        # DMC episodes last 1000 steps, so check the interval in reset using multiples of 1000
        # Check whether to switch tasks
        if self.multi_task and self.total_steps > 0:
            if self.total_steps % self.task_switch_interval == 0:
                self._switch_to_next_task()

        time_step = self._env.reset()
        self.current_state = _flatten_obs(time_step.observation)
        obs = self._get_obs(time_step)
        return obs

    def _switch_to_next_task(self):
        """Switch to the next task."""
        if self.cycle_tasks:
            self.current_task_index = (self.current_task_index + 1) % len(self.task_names)
        else:
            # Choose a random task
            self.current_task_index = np.random.randint(0, len(self.task_names))

        last_task_name = self._current_task_name
        self._current_task_name = self.task_names[self.current_task_index]
        self._env = self._envs[self._current_task_name]
        print(f"Switched task: {last_task_name} to task: {self._current_task_name}")

    def get_task_info(self):
        """Get current task information."""
        return {
            'task_name': self._current_task_name,
            'task_id': self.current_task_index,
            'total_tasks': len(self.task_names),
            'total_steps': self.total_steps
        }

    def render(self, mode='rgb_array', height=None, width=None, camera_id=0):
        assert mode == 'rgb_array', 'only support rgb_array mode, given %s' % mode
        height = height or self._height
        width = width or self._width
        camera_id = camera_id or self._camera_id
        return self._env.physics.render(
            height=height, width=width, camera_id=camera_id
        )


