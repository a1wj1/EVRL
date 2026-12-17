import os
import imageio
import torch
import torchvision
from numpy import ndarray
from argparse import Namespace
from logger import Logger


class VideoRecorder(object):
    def __init__(self, dir_name, height=448, width=448, camera_id=0, fps=25):
        self.dir_name = dir_name
        self.height = height
        self.width = width
        self.camera_id = camera_id
        self.fps = fps
        self.frames = []

    def init(self, enabled=True):
        self.frames = []
        self.enabled = self.dir_name is not None and enabled

    def record(self, env, mode=None):
        if self.enabled:
            frame = env.render(
                mode='rgb_array',
                height=self.height,
                width=self.width,
                camera_id=self.camera_id
            )
            if mode is not None and 'video' in mode:
                _env = env
                while 'video' not in _env.__class__.__name__.lower():
                    _env = _env.env
                frame = _env.apply_to(frame)
            self.frames.append(frame)

    def record_gym(self, env):
        if self.enabled:
            frame = env.render(mode='rgb_array')
            # if self._bg_source:
            #     mask = np.logical_and((frame[:, :, 2] > frame[:, :, 1]), (frame[:, :, 2] > frame[:, :, 0]))  # hardcoded for dmc
            #     bg = self._bg_source.get_image()
            #     frame[mask] = bg[mask]
            self.frames.append(frame)

    def record_mt(self, env):
        if self.enabled:
            frame = env.render(mode='rgb_array')
            # if self._bg_source:
            #     mask = np.logical_and((frame[:, :, 2] > frame[:, :, 1]), (frame[:, :, 2] > frame[:, :, 0]))  # hardcoded for dmc
            #     bg = self._bg_source.get_image()
            #     frame[mask] = bg[mask]
            self.frames.append(frame)

    def record_atari(self, env):
        if self.enabled:
            frame = env.render(mode='rgb_array', height=256, width=256)
            # if self._bg_source:
            #     mask = np.logical_and((frame[:, :, 2] > frame[:, :, 1]), (frame[:, :, 2] > frame[:, :, 0]))  # hardcoded for dmc
            #     bg = self._bg_source.get_image()
            #     frame[mask] = bg[mask]
            self.frames.append(frame)

    def save(self, file_name):
        if self.enabled and self.frames:
            path = os.path.join(self.dir_name, file_name)
            try:
                imageio.mimsave(path, self.frames, fps=self.fps, codec='libx264')
            except Exception as exc:
                print(f'Warning: failed to save video {path}: {exc}')
            finally:
                # Evaluation episodes can contain thousands of high-resolution
                # frames. Release them immediately even when no video backend is
                # installed or encoding fails.
                self.frames.clear()


class AugmentationRecorder(object):
    def __init__(self, dir_name: str, enabled: bool, args: Namespace):
        self.dir_name = dir_name
        self.enabled = enabled
        self.save_every = args.save_aug_every
        self.num_frames = args.frame_stack
        self.save_all_frames = args.save_all_frames
        self.extra_record_steps = [10, 50, 100, 500, 2000, 5000]

    def record(self, obs: ndarray, step: int, masked: bool = False) -> None:
        if self.enabled and (step % self.save_every == 0 or step in self.extra_record_steps):
            aug_type = '_masked' if masked else ''
            for frame in range(self.num_frames):
                if frame == 0 or self.save_all_frames:
                    torchvision.utils.save_image(
                        obs[0][3 * frame:3 * frame + 3] / 255.,
                        os.path.join(self.dir_name, f'step{step}_frame{frame}_augmented{aug_type}_obs.png'))
