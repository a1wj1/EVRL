# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import sys

import torch
import torch.nn as nn
from typing import List, cast
import torch.nn.functional as F


def tie_weights(src, trg):
    assert type(src) == type(trg)
    trg.weight = src.weight
    trg.bias = src.bias

OUT_DIM = {2: 39, 4: 43, 6: 31}
OUT_DIM_84 = {2: 39, 4: 35, 6: 31}
OUT_DIM_64 = {2: 29, 4: 25, 6: 21}
OUT_DIM_108 = {4: 47}
OUT_DIM_128 = {4: 57}

def weight_init(m):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data)
        if hasattr(m.bias, "data"):
            m.bias.data.fill_(0.0)
    elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        gain = nn.init.calculate_gain("relu")
        nn.init.orthogonal_(m.weight.data, gain)
        if hasattr(m.bias, "data"):
            m.bias.data.fill_(0.0)


class ModalEncoder(nn.Module):
    def __init__(self, added_encode_modal):
        super().__init__()
        self.repr_dim = 0
        self.encode_modal = added_encode_modal.encode_modal
        self.num_tasks = getattr(added_encode_modal, "num_tasks", 0)
        if "task_onehot" in added_encode_modal.encode_modal:
            print("-----------------use task onehot-----------------")
            self.repr_dim += self.num_tasks
        elif "task" in added_encode_modal.encode_modal:
            print("-----------------use task-----------------")
            self._task_emb = nn.Embedding(added_encode_modal.num_tasks, added_encode_modal.task_dim, max_norm=1)
            self.repr_dim += added_encode_modal.task_dim
        if "action" in added_encode_modal.encode_modal:
            print("-----------------use action-----------------")
            self._action_emb = nn.Embedding(added_encode_modal.num_actions, added_encode_modal.action_dim, max_norm=1)
            self.repr_dim += added_encode_modal.action_dim
        self.apply(weight_init)

    def forward(self, task_emd, device):
        embs = []
        if "task_onehot" in self.encode_modal:
            if isinstance(task_emd, torch.Tensor):
                task = task_emd.to(device)
            else:
                task = torch.tensor(task_emd, device=device)
            task = task.long().view(-1)
            task_emb = F.one_hot(task, num_classes=self.num_tasks).float()
            embs.append(task_emb)
        elif "task" in self.encode_modal:
            if isinstance(task_emd, torch.Tensor):
                task = task_emd.to(device)
            else:
                task = torch.tensor(task_emd, device=device)
            task_emb = self._task_emb(task.long())
            # print("task_emb:", task_emb.shape)
            if len(task_emb.shape) == 3:
                task_emb = task_emb.squeeze(1)
            # print("task_emb:", task_emb.shape)
            embs.append(task_emb)
        if "action" in self.encode_modal:
            action = torch.tensor(obs['action'], device=device)
            action_emb = self._action_emb(action.long())
            if len(action_emb.shape) == 3:
                action_emb = action_emb.squeeze(1)
            embs.append(action_emb)
        return torch.cat(embs, dim=-1)

    def copy_conv_weights_from(self, other: 'ModalEncoder'):
        """
        Copy embedding weights from another ModalEncoder instance.
        Works for both 'task' and 'action' embeddings.

        Usage:
        encoder_target = ModalEncoder(added_encode_modal)
        encoder_source = ModalEncoder(added_encode_modal)
        encoder_source.copy_embedding_weights_from(encoder_target)
        """
        # Check that both models use the same encoding mode
        if self.encode_modal != other.encode_modal:
            raise ValueError(f"Encoding modes mismatch: {self.encode_modal} vs {other.encode_modal}")

        # Copy the task embedding
        if "task" in self.encode_modal and "task" in other.encode_modal:
            self._task_emb.weight.data.copy_(other._task_emb.weight.data)

        # Copy the action embedding
        if "action" in self.encode_modal and "action" in other.encode_modal:
            self._action_emb.weight.data.copy_(other._action_emb.weight.data)


class CenterCrop(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        assert x.ndim == 4, 'input must be a 4D tensor'
        # Crop directly to the target size without requiring 100x100 input
        h, w = x.size(2), x.size(3)
        if h == self.size and w == self.size:
            return x
        p = (h - self.size) // 2
        return x[:, :, p:p + self.size, p:p + self.size]  # Crop to the target size


class VAEEncoder(nn.Module):
    def __init__(
            self,
            env_obs_shape,
            feature_dim,  # 50
            num_layers=2,  # 2
            num_filters=32,
            stride=None,
            added_encode_modal=None
    ):
        super().__init__()
        assert len(env_obs_shape) == 3, f"env_obs_shape must be 3D (C,H,W), got {env_obs_shape}"
        self.input_channels = env_obs_shape[0]  # Infer the channel count
        self.crop_size = 84  # Fixed crop size

        # Infer the CNN output size from the 84x84 crop
        h, w = self.crop_size, self.crop_size
        for _ in range(2):
            h = (h + 1) // 2
            w = (w + 1) // 2
        self.cnn_output_size = num_filters * 2 * h * w

        self.CenterCrop = CenterCrop(size=self.crop_size)
        self.cnn = nn.Sequential(
            nn.Conv2d(self.input_channels, num_filters, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(num_filters),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(num_filters, num_filters * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(num_filters * 2),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Flatten()
        )
        self.cnn_to_hidden = nn.Linear(self.cnn_output_size, 400)  # 400 is the hidden layer size

        hidden_dim = 400
        latent_dim = 10
        self.input_dim = hidden_dim + 768  # 400 + 768 = 1168

        # encoder
        self.trunk = self.build_mlp(input_dim=self.input_dim,
                                    hidden_dim=hidden_dim,
                                    output_dim=hidden_dim,
                                    num_layers=num_layers,
                                    output_activation=True)
        self.mu_latent = nn.Linear(hidden_dim, latent_dim)
        self.log_var_latent = nn.Linear(hidden_dim, latent_dim)

        # decoder
        self.decoder_context = self.build_mlp(
            input_dim=latent_dim,
            hidden_dim=hidden_dim,
            output_dim=768,
            num_layers=num_layers + 1,
            output_activation=False)
        self.decoder_state = self.build_mlp(
            input_dim=63526,
            hidden_dim=hidden_dim,
            output_dim=self.input_channels * self.crop_size * self.crop_size,
            num_layers=num_layers + 1,
            output_activation=False)

        self._init_weights()

    def _init_weights(self):
        """Use He initialization for ReLU activations."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def build_mlp(self, input_dim, hidden_dim, output_dim, num_layers, output_activation=False):
        mods = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 1):
            mods += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        if output_activation:
            mods += [nn.Linear(hidden_dim, output_dim), nn.ReLU()]
        else:
            mods += [nn.Linear(hidden_dim, output_dim)]
        return nn.Sequential(*mods)

    def sample(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return eps * std + mu

    def forward(self, obs, modal_emb, action, should_reconst=False, detach=False):
        # 1. Crop 100x100 or 84x84 input to 84x84
        obs = self.CenterCrop(obs)  # Accept 84x84 input
        # if torch.isnan(obs).any():
        #     print("obs contains NaNs!")
        # else:
        #     print("obs contains no NaNs")

        # 2. CNN processing (84x84 input)
        cnn_out = self.cnn(obs)  # (batch, self.cnn_output_size)
        cnn_out = self.cnn_to_hidden(cnn_out)
        cnn_out = F.relu(cnn_out)
        # print("cnn_out:", cnn_out)
        # if torch.isnan(cnn_out).any():
        #     print("cnn_out contains NaNs!")
        # else:
        #     print("cnn_out contains no NaNs")
        # 3. Concatenate the context
        if modal_emb is not None:
            combined = torch.cat([cnn_out, modal_emb], dim=-1)
        else:
            sys.exit("modal_emb should not be None")

        # === Keep the original MLP processing ===
        trunk_out = self.trunk(combined)  # (batch, 400)
        mu = self.mu_latent(trunk_out)  # (batch, 10)
        log_var = self.log_var_latent(trunk_out)  # (batch, 10)

        z = self.sample(mu, log_var)
        reconst = {}

        if should_reconst:
            # Reconstruct the state from latent z, the original image and the action
            obs_flat = obs.view(obs.size(0), -1)  # (batch, )
            decoder_input = torch.cat([z, obs_flat, action], dim=-1)
            next_obs_flat = self.decoder_state(decoder_input)  # (batch, )
            reconst['next_obs'] = next_obs_flat.view(obs.size(0), *obs.shape[1:])
            # Reconstruct context from latent z alone
            reconst['context'] = torch.tanh(self.decoder_context(z))

        if detach:
            z = z.detach()
            mu = mu.detach()
            log_var = log_var.detach()

        return z, mu, log_var, reconst, cnn_out

    def copy_conv_weights_from(self, other: 'VAEEncoder'):
        """
        Copy only CNN convolution weights, excluding the MLP
        Transfer the pretrained image feature extractor
        """
        if not hasattr(self, 'cnn') or not hasattr(other, 'cnn'):
            raise RuntimeError("Both models must have 'cnn' attribute")

        # Get all convolutional layers in the CNN
        self_convs = [m for m in self.cnn.modules() if isinstance(m, nn.Conv2d)]
        other_convs = [m for m in other.cnn.modules() if isinstance(m, nn.Conv2d)]

        if len(self_convs) != len(other_convs):
            raise ValueError(f"Conv layer count mismatch: {len(self_convs)} vs {len(other_convs)}")

        # Copy weights layer by layer
        for i, (s_conv, o_conv) in enumerate(zip(self_convs, other_convs)):
            s_conv.weight.data.copy_(o_conv.weight.data)
            if s_conv.bias is not None and o_conv.bias is not None:
                s_conv.bias.data.copy_(o_conv.bias.data)

    def log(self, L, step, log_freq=1000):
        """Log parameters and intermediate values to TensorBoard."""
        if step % log_freq != 0:
            return

        # 1. Log key parameters
        L.log_param('train_vae/cnn_conv1', self.cnn[0].weight, step)
        L.log_param('train_vae/cnn_conv2', self.cnn[3].weight, step)
        L.log_param('train_vae/cnn_to_hidden', self.cnn_to_hidden.weight, step)
        L.log_param('train_vae/mu_latent', self.mu_latent.weight, step)
        L.log_param('train_vae/log_var_latent', self.log_var_latent.weight, step)

        # # 2. Log intermediate values stored in self.outputs by the training loop
        # for k, v in self.outputs.items():
        #     # Log histograms
        #     L.log_histogram(f'train_vae/{k}_hist', v, step)
        #
        #     # Log images only for image tensors
        #     if len(v.shape) > 2:
        #         L.log_image(f'train_vae/{k}_img', v[0], step)
        #
        # # 3. Log other key layers
        # L.log_param('train_vae/trunk_fc1', self.trunk[0].weight, step)
        # L.log_param('train_vae/trunk_fc2', self.trunk[2].weight, step)
        # L.log_param('train_vae/decoder_context', self.decoder_context[0].weight, step)
        # L.log_param('train_vae/decoder_state', self.decoder_state[0].weight, step)
        #
        # # 4. Clear outputs to prevent memory buildup
        # self.outputs = {}


# class PixelEncoder(nn.Module):
#     """Convolutional encoder of pixels observations."""
#
#     def __init__(self, obs_shape, feature_dim, num_layers=2, num_filters=32, stride=None, added_encode_modal=None):
#         super().__init__()
#
#         assert len(obs_shape) == 3
#         assert added_encode_modal is None
#
#         self.feature_dim = feature_dim
#         self.num_layers = num_layers
#
#         self.convs = nn.ModuleList(
#             [nn.Conv2d(obs_shape[0], num_filters, 3, stride=2)]
#         )
#         for i in range(num_layers - 1):
#             self.convs.append(nn.Conv2d(num_filters, num_filters, 3, stride=1))
#
#         out_dim = {2: 39, 4: 35, 6: 31}[num_layers]
#         # print("num_filters * out_dim * out_dim:", num_filters * out_dim * out_dim)
#         # print("num_filters:", num_filters)
#         # print("out_dim:", out_dim)
#         # self.fc = nn.Linear(num_filters * out_dim * out_dim, self.feature_dim)
#         self.fc = nn.Linear(num_filters * out_dim * out_dim, self.feature_dim)
#
#         self.ln = nn.LayerNorm(self.feature_dim)
#
#         self.outputs = dict()
#
#     def reparameterize(self, mu, logstd):
#         std = torch.exp(logstd)
#         eps = torch.randn_like(std)
#         return mu + eps * std
#
#     def forward_conv(self, obs):
#         obs = obs / 255.
#         self.outputs['obs'] = obs
#
#         conv = torch.relu(self.convs[0](obs))
#         self.outputs['conv1'] = conv
#
#         for i in range(1, self.num_layers):
#             conv = torch.relu(self.convs[i](conv))
#             self.outputs['conv%s' % (i + 1)] = conv
#
#         h = conv.view(conv.size(0), -1)
#         return h
#
#     def forward(self, obs, detach=False):
#         # print("obs:", obs.shape)
#         h = self.forward_conv(obs)
#
#         if detach:
#             h = h.detach()
#
#         # h: torch.Size([1, 4096])
#         # print("h:", h.shape)
#         h_fc = self.fc(h)
#         self.outputs['fc'] = h_fc
#
#         out = self.ln(h_fc)
#         self.outputs['ln'] = out
#
#         return out
#
#     def copy_conv_weights_from(self, source):
#         """Tie convolutional layers"""
#         # only tie conv layers
#         for i in range(self.num_layers):
#             tie_weights(src=source.convs[i], trg=self.convs[i])
#
#     def log(self, L, step, log_freq):
#         if step % log_freq != 0:
#             return
#
#         for k, v in self.outputs.items():
#             L.log_histogram('train_encoder/%s_hist' % k, v, step)
#             if len(v.shape) > 2:
#                 L.log_image('train_encoder/%s_img' % k, v[0], step)
#
#         for i in range(self.num_layers):
#             L.log_param('train_encoder/conv%s' % (i + 1), self.convs[i], step)
#         L.log_param('train_encoder/fc', self.fc, step)
#         L.log_param('train_encoder/ln', self.ln, step)

class PixelEncoder(nn.Module):
    """Convolutional encoder of pixels observations."""

    def __init__(self, obs_shape, feature_dim, num_layers=2, num_filters=32, stride=None, added_encode_modal=None):
        super().__init__()
        assert len(obs_shape) == 3

        self.feature_dim = feature_dim
        self.num_layers = num_layers
        # self.obs_shape = obs_shape

        self.convs = nn.ModuleList(
            [nn.Conv2d(obs_shape[0], num_filters, 3, stride=2)]
        )
        for i in range(num_layers - 1):
            self.convs.append(nn.Conv2d(num_filters, num_filters, 3, stride=1))

        if obs_shape[-1] == 128:
            assert num_layers in OUT_DIM_128
            out_dim = OUT_DIM_128[num_layers]
        elif obs_shape[-1] == 108:
            assert num_layers in OUT_DIM_108
            out_dim = OUT_DIM_108[num_layers]
        elif obs_shape[-1] == 84:
            assert num_layers in OUT_DIM_84
            out_dim = OUT_DIM_84[num_layers]
        elif obs_shape[-1] == 64:
            out_dim = OUT_DIM_64[num_layers]
        else:
            print("obs_shape:", obs_shape)
            out_dim = OUT_DIM[num_layers]

        self.fc = nn.Linear(num_filters * out_dim * out_dim, self.feature_dim)
        self.ln = nn.LayerNorm(self.feature_dim)

        self.outputs = dict()

    def reparameterize(self, mu, logstd):
        std = torch.exp(logstd)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward_conv(self, obs):
        obs = obs / 255.
        self.outputs['obs'] = obs

        conv = torch.relu(self.convs[0](obs))
        self.outputs['conv1'] = conv

        for i in range(1, self.num_layers):
            conv = torch.relu(self.convs[i](conv))
            self.outputs['conv%s' % (i + 1)] = conv

        h = conv.view(conv.size(0), -1)
        return h

    def forward(self, obs, detach=False):
        # return out
        h = self.forward_conv(obs)

        if detach:
            h = h.detach()

        h_fc = self.fc(h)
        self.outputs['fc'] = h_fc

        out = self.ln(h_fc)
        self.outputs['ln'] = out

        return out

    def copy_conv_weights_from(self, source):
        """Tie convolutional layers"""
        # only tie conv layers
        for i in range(self.num_layers):
            tie_weights(src=source.convs[i], trg=self.convs[i])

    def log(self, L, step, log_freq):
        if step % log_freq != 0:
            return

        for k, v in self.outputs.items():
            L.log_histogram('train_encoder/%s_hist' % k, v, step)
            if len(v.shape) > 2:
                L.log_image('train_encoder/%s_img' % k, v[0], step)

        for i in range(self.num_layers):
            L.log_param('train_encoder/conv%s' % (i + 1), self.convs[i], step)
        L.log_param('train_encoder/fc', self.fc, step)
        L.log_param('train_encoder/ln', self.ln, step)


class PixelEncoderCarla(PixelEncoder):
    """Convolutional encoder of pixels observations."""

    def __init__(self, obs_shape, feature_dim, num_layers=2, num_filters=32, stride=1, added_encode_modal=None):
        super(PixelEncoder, self).__init__()

        assert len(obs_shape) == 3

        self.feature_dim = feature_dim
        self.num_layers = num_layers

        # Preserve the original CARLA encoder exactly when num_filters=32,
        # while allowing the capacity-control model to scale the CNN width.
        self.convs = nn.ModuleList()
        self.convs.append(nn.Conv2d(obs_shape[0], 2 * num_filters, 5, stride=2))
        self.convs.append(nn.Conv2d(2 * num_filters, 4 * num_filters, 3, stride=2))
        self.convs.append(nn.Conv2d(4 * num_filters, 8 * num_filters, 3, stride=2))
        self.convs.append(nn.Conv2d(8 * num_filters, 8 * num_filters, 3, stride=2))

        out_dims = 16  # 1 cameras
        # out_dims = 56  # 3 cameras
        # out_dims = 100  # 5 cameras
        # self.fc = nn.Linear(576 * out_dims, self.feature_dim)
        # self.fc = nn.Linear(256 * out_dims, self.feature_dim)
        # self.fc = nn.Linear(400 * out_dims, self.feature_dim)
        # print("obs_shape[-1]:", obs_shape[-1])
        if obs_shape[-1] == 108:
            assert num_layers in OUT_DIM_108
            out_dim = OUT_DIM_108[num_layers]
        elif obs_shape[-1] == 64:
            out_dim = OUT_DIM_64[num_layers]
        elif obs_shape[-1] == 84:
            out_dim = 128
        else:
            out_dim = 288

        self.fc = nn.Linear(num_filters * out_dim, self.feature_dim)

        self.ln = nn.LayerNorm(self.feature_dim)

        self.outputs = dict()


# class PixelEncoderCarla(PixelEncoder):
#     """Convolutional encoder of pixels observations."""
#     def __init__(self, obs_shape, feature_dim, num_layers=2, num_filters=32, stride=1):
#         super(PixelEncoder, self).__init__()
#
#         assert len(obs_shape) == 3
#
#         self.feature_dim = feature_dim
#         self.num_layers = num_layers
#
#         self.convs = nn.ModuleList(
#             [nn.Conv2d(obs_shape[0], num_filters, 3, stride=2)]
#         )
#         for i in range(num_layers - 1):
#             self.convs.append(nn.Conv2d(num_filters, num_filters, 3, stride=stride))
#
#         out_dims = 1225  # if defaults change, adjust this as needed
#         self.fc = nn.Linear(num_filters * out_dims, self.feature_dim)
#         self.ln = nn.LayerNorm(self.feature_dim)
#
#         self.outputs = dict()


class IdentityEncoder(nn.Module):
    def __init__(self, obs_shape, feature_dim, num_layers, num_filters):
        super().__init__()

        assert len(obs_shape) == 1
        self.feature_dim = obs_shape[0]

    def forward(self, obs, detach=False):
        return obs

    def copy_conv_weights_from(self, source):
        pass

    def log(self, L, step, log_freq):
        pass


_AVAILABLE_ENCODERS = {'pixel': PixelEncoder,
                       'vae': VAEEncoder,
                       'pixelCarla': PixelEncoderCarla,
                       'identity': IdentityEncoder}


def make_encoder(
        encoder_type, obs_shape, feature_dim, num_layers, num_filters, stride, added_encode_modal
):
    assert encoder_type in _AVAILABLE_ENCODERS
    return _AVAILABLE_ENCODERS[encoder_type](
        obs_shape, feature_dim, num_layers, num_filters, stride, added_encode_modal
    )
