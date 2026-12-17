# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import utils_mt as utils
from agent.sac_ae import Actor, Critic, weight_init, LOG_FREQ
from agent.transition_model import make_transition_model
from agent.decoder import make_decoder
from torch.distributions import MultivariateNormal, kl_divergence
from torch.nn import functional as F


def _sample_source_critic_transitions(replay_buffer, target_task_id, batch_size):
    """Draw a source-only critic batch directly from the labeled memory pool."""
    if not replay_buffer.should_use_rehearsal or not hasattr(replay_buffer, 'memory'):
        raise RuntimeError('Source-only critic requires an enabled source memory.')
    memory = replay_buffer.memory.memory
    target_task_id = int(target_task_id)
    task_ids = np.asarray(
        [replay_buffer.env_name2id[name] for name in memory['task_names']],
        dtype=np.int64,
    )
    source_indices = np.flatnonzero(task_ids != target_task_id)
    if source_indices.size == 0:
        raise RuntimeError(
            f'No source memory entries for target_task_id={target_task_id}; '
            f'memory_task_ids={np.unique(task_ids).tolist()}'
        )
    chosen = np.random.choice(source_indices, size=int(batch_size), replace=True)
    chosen_ids = task_ids[chosen]
    if np.any(chosen_ids == target_task_id):
        raise RuntimeError('Source-only critic sampler selected a target entry.')

    def stack(field, dtype=None):
        values = np.stack([memory[field][int(idx)] for idx in chosen])
        return torch.as_tensor(values, device=replay_buffer.device, dtype=dtype)

    return (
        stack('obs').float(),
        stack('rl_actions', torch.float32),
        stack('rewards', torch.float32).reshape(batch_size, 1),
        stack('next_obs').float(),
        stack('not_dones', torch.float32).reshape(batch_size, 1),
        torch.as_tensor(chosen_ids, device=replay_buffer.device,
                        dtype=torch.int32).reshape(batch_size, 1),
    )


class MYAgent(object):
    """Baseline algorithm with transition model and various decoder types."""

    def __init__(
            self,
            obs_shape,
            action_shape,
            device,
            hidden_dim=256,
            discount=0.99,
            init_temperature=0.01,
            alpha_lr=1e-3,
            alpha_beta=0.9,
            actor_lr=1e-3,
            actor_beta=0.9,
            actor_log_std_min=-10,
            actor_log_std_max=2,
            actor_update_freq=2,
            encoder_stride=2,
            critic_lr=1e-3,
            critic_beta=0.9,
            critic_tau=0.005,
            critic_target_update_freq=2,
            encoder_type='pixel',
            encoder_feature_dim=50,
            encoder_lr=1e-3,
            encoder_tau=0.005,
            decoder_type='pixel',
            decoder_lr=1e-3,
            decoder_update_freq=1,
            decoder_weight_lambda=0.0,
            transition_model_type='deterministic',
            num_layers=4,
            num_filters=32,
            # MTSAC parameters
            added_encode_modal=None,
            use_mtsac=True,  # Multi-task SAC with a shared actor and task-specific alpha
            use_mhsac=False,  # Multi-head SAC with a separate actor per task
            vlm_loss_weight=5.0,
            num_tasks=3  # Fixed
    ):
        super(MYAgent, self).__init__()
        self.reconstruction = False
        if decoder_type == 'reconstruction':
            decoder_type = 'pixel'
            self.reconstruction = True
        self.device = device
        self.discount = discount
        self.critic_tau = critic_tau
        self.encoder_tau = encoder_tau
        self.actor_update_freq = actor_update_freq
        self.critic_target_update_freq = critic_target_update_freq
        self.decoder_update_freq = decoder_update_freq
        self.decoder_type = decoder_type
        self.best_reward = -1e10
        self.best_cl_reward = -1e10
        self.best_reward_encoder = -1e10
        self.Q_count = 0
        self.reset = False
        self.alpha_lr = alpha_lr
        self.alpha_beta = alpha_beta
        self.action_shape = action_shape
        self.decoder_lr = decoder_lr
        self.decoder_weight_lambda = decoder_weight_lambda
        self.encoder_lr = encoder_lr
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.actor_beta = actor_beta
        self.critic_beta = critic_beta
        self.vlm_loss_weight = float(vlm_loss_weight)
        self.entropy = torch.tensor(1.0)
        self.target_policy_entropy = None
        self.track_target_entropy = False
        # MTSAC parameters
        self.use_mtsac = False
        self.num_tasks = num_tasks if use_mtsac else 1
        print("self.use_mtsac:", self.use_mtsac)

        self.actor = Actor(
            obs_shape, action_shape, hidden_dim, encoder_type,
            encoder_feature_dim, actor_log_std_min, actor_log_std_max,
            num_layers, num_filters, encoder_stride, added_encode_modal, device
        ).to(device)

        self.critic = Critic(
            obs_shape, action_shape, hidden_dim, encoder_type,
            encoder_feature_dim, num_layers, num_filters, encoder_stride, added_encode_modal, device
        ).to(device)

        self.critic_target = Critic(
            obs_shape, action_shape, hidden_dim, encoder_type,
            encoder_feature_dim, num_layers, num_filters, encoder_stride, added_encode_modal, device
        ).to(device)

        self.critic_target.load_state_dict(self.critic.state_dict())
        self._maybe_freeze_task_embeddings()

        self.transition_model = make_transition_model(
            transition_model_type, encoder_feature_dim, action_shape
        ).to(device)

        self.reward_decoder = nn.Sequential(
            nn.Linear(encoder_feature_dim + action_shape[0], 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 1)).to(device)

        self.decoder_params = list(self.transition_model.parameters()) + list(self.reward_decoder.parameters())

        # tie encoders between actor and critic
        self.actor.encoder.copy_conv_weights_from(self.critic.encoder)

        # MTSAC: Maintain a separate alpha for each task
        self.init_temperature = init_temperature
        if self.use_mtsac:
            self.log_alpha = torch.tensor([np.log(init_temperature)] * self.num_tasks,
                                          dtype=torch.float32).to(device)
        else:
            self.log_alpha = torch.tensor(np.log(init_temperature),
                                          dtype=torch.float32).to(device)
        self.log_alpha.requires_grad = True

        # set target entropy to -|A|
        self.target_entropy = -np.prod(action_shape)

        self.decoder = None
        if decoder_type == 'pixel':
            # create decoder
            self.decoder = make_decoder(
                decoder_type, obs_shape, encoder_feature_dim, num_layers,
                num_filters
            ).to(device)
            self.decoder.apply(weight_init)
            self.decoder_params += list(self.decoder.parameters())

        self.decoder_optimizer = torch.optim.Adam(
            self.decoder_params,
            lr=decoder_lr,
            weight_decay=decoder_weight_lambda
        )
        # optimizer for critic encoder for reconstruction loss
        self.encoder_optimizer = torch.optim.Adam(
            self.critic.encoder.parameters(), lr=encoder_lr
        )

        # optimizers
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=actor_lr, betas=(actor_beta, 0.999)
        )

        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=critic_lr, betas=(critic_beta, 0.999)
        )

        self.log_alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr, betas=(alpha_beta, 0.999))

        self.train()
        self.critic_target.train()

        # Store the current entropy
        self.current_entropy_val = None
        self.current_weight = 1.0
        self.scheme = "D"

        # ---------- Guidance and adaptive alpha ----------
        self.guidance_ema = None  # guidance exponential moving average
        self.alpha_ema = None  # alpha EMA as the upper bound for exploration
        self.transition_loss_ema = None
        self.transition_loss_ema_max = None
        self.transition_loss_var_ema = None
        self.transition_loss_ema_fast = None
        self.transition_loss_init = None
        self.relative_drop_ema = None
        self.trend_ema = None

        self.action_dist_ema = None
        self.action_dist_var_ema = None

        # ---------- Critic trust warmup ----------
        self.q_trust_warmup_steps = 10000  # Gradually increase reliance on Q differences over the first N steps
        self.train_step = 0  # Global step count incremented after each critic/actor update
        self.critic_loss_ema = None

        # Add a policy distillation weight
        self.kl_weight = 1.0  # Policy distillation weight
        self.kl_weight_decay = 0.995  # Decay factor per epoch
        print(f"----------------{self.scheme}----------------")

    def train(self, training=True):
        self.training = training
        self.actor.train(training)
        self.critic.train(training)

        if self.decoder is not None:
            self.decoder.train(training)

    def _maybe_freeze_task_embeddings(self):
        modal_encoders = []
        for module in (self.actor, self.critic, self.critic_target):
            modal_encoder = getattr(module, 'modal_encoder', None)
            if modal_encoder is not None and hasattr(modal_encoder, '_task_emb'):
                modal_encoders.append(modal_encoder)

        if not modal_encoders:
            return

        reference_state = modal_encoders[0]._task_emb.state_dict()
        for modal_encoder in modal_encoders[1:]:
            modal_encoder._task_emb.load_state_dict(reference_state)

        for modal_encoder in modal_encoders:
            for param in modal_encoder._task_emb.parameters():
                param.requires_grad = False

        print('----------------freeze task embedding------------------')

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def select_action(self, obs, task_emd):
        with torch.no_grad():
            obs = torch.FloatTensor(obs).to(self.device)
            obs = obs.unsqueeze(0)
            mu, _, _, _ = self.actor(obs, task_emd, compute_pi=False, compute_log_pi=False)
            return mu.cpu().data.numpy().flatten()

    def sample_action(self, obs, task_emd):
        with torch.no_grad():
            obs = torch.FloatTensor(obs).to(self.device)
            obs = obs.unsqueeze(0)
            mu, pi, _, _ = self.actor(obs, task_emd, compute_log_pi=False)
            return pi.cpu().data.numpy().flatten()

    def _get_task_ids(self, task_id):
        """Extract the task ID from task_id."""
        if isinstance(task_id, torch.Tensor):
            return task_id.long()
        else:
            return torch.tensor(task_id, dtype=torch.long, device=self.device)

    def update_critic(self, obs, action, reward, next_obs, not_done, task_id, L, step):

        with torch.no_grad():
            _, policy_action, log_pi, _ = self.actor(next_obs, task_id)

            # MTSAC: Select alpha for the current task
            if self.use_mtsac:
                task_ids = self._get_task_ids(task_id)
                current_alpha = self.alpha[task_ids]
            else:
                current_alpha = self.alpha.detach()

            target_Q1, target_Q2 = self.critic_target(next_obs, policy_action, task_id)
            target_V = torch.min(target_Q1, target_Q2) - current_alpha * log_pi
            target_Q = reward + (not_done * self.discount * target_V)

        # get current Q estimates
        current_Q1, current_Q2 = self.critic(obs, action, task_id, detach_encoder=False)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        L.log('train_critic/loss', critic_loss, step)

        self.last_critic_loss = critic_loss.detach()  # Keep a scalar tensor of shape ()

        if self.critic_loss_ema is None:
            self.critic_loss_ema = self.last_critic_loss.clone()
        else:
            self.critic_loss_ema = 0.99 * self.critic_loss_ema + 0.01 * self.last_critic_loss

        # Optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        self.critic.log(L, step)

    def generalized_sigmoid(self, x):
        return torch.sigmoid(x / 0.02)  # 0.02 is the temperature parameter controlling curve steepness

    def update_actor_and_alpha(self, obs, next_obs, replay_buffer, similarity, L, step, VLM_action, action, task_id,
                               current_task_name="", Loss_type="value", ft_count=0, warnming_up=3,
                               disable_vlm_guidance=False, guidance_mode="auto"):

        # detach encoder, so we don't update it with the actor loss
        _, pi, log_pi, log_std = self.actor(obs, task_id, detach_encoder=True)

        actor_Q1_pi, actor_Q2_pi = self.critic(obs, pi, task_id, detach_encoder=True)
        actor_Q_pi = torch.min(actor_Q1_pi, actor_Q2_pi)

        # MTSAC: Select alpha for the current task
        if self.use_mtsac:
            task_ids = self._get_task_ids(task_id)
            current_alpha = self.alpha[task_ids].detach()
        else:
            current_alpha = self.alpha.detach()

        resolved_guidance_mode = guidance_mode
        if resolved_guidance_mode == "auto":
            resolved_guidance_mode = "covr" if Loss_type == "loss" else "dual"

        if disable_vlm_guidance:
            actor_loss = (current_alpha * log_pi - actor_Q_pi).mean()
        elif resolved_guidance_mode == "covr":
            actor_loss = (current_alpha * log_pi - actor_Q_pi).mean()
            vlm_loss = F.mse_loss(pi, VLM_action)
            if ft_count >= warnming_up:
                actor_loss += vlm_loss
        elif resolved_guidance_mode == "dual" and (Loss_type == "similarity" or Loss_type == "expert"):
            actor_loss = (current_alpha * log_pi - actor_Q_pi).mean()
            vlm_loss = F.mse_loss(pi, VLM_action, reduction='none')
            L.log(f'train_actor/{current_task_name}/vlm_loss_1', vlm_loss.mean(), step)
            with torch.no_grad():
                vlm_Q1, vlm_Q2 = self.critic(obs, VLM_action, task_id, detach_encoder=True)
                vlm_Q = torch.min(vlm_Q1, vlm_Q2).squeeze(-1)
                pi_Q = actor_Q_pi.squeeze(-1)
                Q_adv = vlm_Q - pi_Q
                L.log(f'train_actor/{current_task_name}/Q_relu', torch.relu(Q_adv).mean(), step)
                L.log(f'train_actor/{current_task_name}/Q_adv', Q_adv.mean(), step)
                L.log(f'train_actor/{current_task_name}/Q_adv_positive_ratio', (Q_adv > 0).float().mean(), step)
                
                q_margin = 0.00
                vlm_credibility = torch.sigmoid((Q_adv - q_margin) / 0.02)
                vlm_credibility = vlm_credibility * (Q_adv > q_margin).float()
                # Ablation override: ignore Q_adv and sample credibility from U(0, 1).
                # vlm_credibility = torch.rand_like(vlm_credibility)  # (B,)
                vlm_credibility = vlm_credibility.unsqueeze(-1)
                L.log(f'train_actor/{current_task_name}/Q_adv_margin_ratio', (Q_adv > q_margin).float().mean(), step)

                sim = similarity.detach()
                if sim.dim() == 1:
                    sim = sim.unsqueeze(-1)
            
                L.log(f'train_actor/{current_task_name}/vlm_credibility', vlm_credibility.mean(), step)
                L.log(f'train_actor/{current_task_name}/similarity', similarity.mean(), step)
            
            if ft_count > warnming_up:
                weighted_vlm_loss = self.vlm_loss_weight * sim * vlm_credibility.detach()
                vlm_loss = weighted_vlm_loss * vlm_loss
                actor_loss += vlm_loss.mean()
            
            # 
            L.log(f'train_actor/{current_task_name}/vlm_loss_2', vlm_loss.mean(), step)
        else:
            actor_loss = (current_alpha * log_pi - actor_Q_pi).mean()
            with torch.no_grad():
                vlm_Q1, vlm_Q2 = self.critic(obs, VLM_action, task_id, detach_encoder=True)
                pi_Q1, pi_Q2 = self.critic(obs, pi, task_id, detach_encoder=True)
                vlm_Q = torch.min(vlm_Q1, vlm_Q2).squeeze(-1)  # (B,)
                pi_Q = torch.min(pi_Q1, pi_Q2).squeeze(-1)  # (B,)
                Q_adv = vlm_Q - pi_Q  # (B,)
                L.log(f'train_actor/{current_task_name}/Q_relu', torch.relu(Q_adv).mean(), step)
                L.log(f'train_actor/{current_task_name}/Q_adv', Q_adv.mean(), step)
                L.log(f'train_actor/{current_task_name}/Q_adv_positive_ratio', (Q_adv > 0).float().mean(), step)

        L.log(f'train_actor/{current_task_name}/loss', actor_loss, step)
        L.log(f'train_actor/{current_task_name}/target_entropy', self.target_entropy, step)
        # Compute entropy
        entropy = 0.5 * log_std.shape[1] * (1.0 + np.log(2 * np.pi)) + log_std.sum(dim=-1)
        mean_entropy = entropy.mean().item()  # Convert to a Python scalar
        if self.track_target_entropy:
            target_mask = task_id.view(-1).long() == int(current_task_name)
            if target_mask.any():
                self.target_policy_entropy = entropy[target_mask].detach().mean().item()

        L.log(f'train_actor/{current_task_name}/entropy', mean_entropy, step)
        L.log(f'train_actor/{current_task_name}/log_std', log_std.mean(), step)
        L.log(f'train_actor/{current_task_name}/log_pi', log_pi.mean(), step)

        # optimize the actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        self.actor.log(L, step)

        if self.use_mtsac:
            # Compute the alpha loss separately for each task
            task_ids = self._get_task_ids(task_id)
            alpha_loss_per_task = self.alpha[task_ids] * (-log_pi - self.target_entropy).detach()
            alpha_loss = alpha_loss_per_task.mean()

            # Log alpha for each task
            if L is not None:
                task_ids_np = task_ids.cpu().numpy()
                for i in range(self.num_tasks):
                    task_mask = (task_ids_np == i)
                    if np.any(task_mask):
                        L.log(f'train_alpha/task_{i}_value', self.alpha[i].item(), step)
        else:
            alpha_loss = (self.alpha * (-log_pi - self.target_entropy).detach()).mean()

        L.log('train_alpha/{}/loss'.format(current_task_name), alpha_loss, step)
        L.log('train_alpha/{}/global_value'.format(current_task_name),
              self.alpha.mean() if self.use_mtsac else self.alpha.item(), step)

        # optimize the log_alpha
        self.log_alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.log_alpha_optimizer.step()

    def update_transition_reward_model(self, obs, action, next_obs, reward, L, step, current_task_name):
        h = self.critic.encoder(obs)
        pred_next_latent_mu, pred_next_latent_sigma = self.transition_model(torch.cat([h, action], dim=1))
        if pred_next_latent_sigma is None:
            pred_next_latent_sigma = torch.ones_like(pred_next_latent_mu)

        next_h = self.critic.encoder(next_obs)
        diff = (pred_next_latent_mu - next_h.detach()) / pred_next_latent_sigma
        loss = torch.mean(0.5 * diff.pow(2) + torch.log(pred_next_latent_sigma))
        # L.log('train_ae/transition_loss', loss, step)
        L.log(f'train_ae/{current_task_name}/transition_loss', loss, step)

        pred_next_reward = self.reward_decoder(torch.cat([h, action], dim=1))
        reward_loss = F.mse_loss(pred_next_reward, reward)

        total_loss = loss + reward_loss

        self.encoder_optimizer.zero_grad()
        self.decoder_optimizer.zero_grad()
        total_loss.backward()
        self.encoder_optimizer.step()
        self.decoder_optimizer.step()

    def update_decoder(self, obs, action, target_obs, L, step):  # uses transition model
        # image might be stacked, just grab the first 3 (rgb)!
        assert target_obs.dim() == 4
        target_obs = target_obs[:, :3, :, :]

        h = self.critic.encoder(obs)
        if not self.reconstruction:
            next_h = self.transition_model.sample_prediction(torch.cat([h, action], dim=1))
            if target_obs.dim() == 4:
                # preprocess images to be in [-0.5, 0.5] range
                target_obs = utils.preprocess_obs(target_obs)
            rec_obs = self.decoder(next_h)
            loss = F.mse_loss(target_obs, rec_obs)
        else:
            rec_obs = self.decoder(h)
            loss = F.mse_loss(obs, rec_obs)

        self.encoder_optimizer.zero_grad()
        self.decoder_optimizer.zero_grad()
        loss.backward()

        self.encoder_optimizer.step()
        self.decoder_optimizer.step()
        L.log('train_ae/ae_loss', loss, step)

        self.decoder.log(L, step, log_freq=LOG_FREQ)

    def get_encoder_feat_baseline(self, obs):
        obs = torch.FloatTensor(obs).to(self.device)
        obs = obs.unsqueeze(0)
        h = self.critic.encoder(obs)
        # h torch.Size([1, 100])
        # print("h", h.shape)
        h = h.squeeze(0)
        return h.detach()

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
        alpha = low_alpha + (high_alpha - low_alpha) * (sig)

        return alpha

    def get_rehearsal_ratio(self, current_step, total_steps=30000, init_steps=0,
                            fixed_ratio=None, start_ratio=1.0):
        """Use a fixed ratio or decay the requested start ratio to zero by 30k steps."""
        if fixed_ratio is not None:
            if not 0.0 <= fixed_ratio <= 1.0:
                raise ValueError(f"fixed rehearsal ratio must be in [0, 1], got {fixed_ratio}")
            return fixed_ratio
        ratio = max(0, start_ratio * (1.0 - current_step / 30000))
        return ratio
    
    def update(self, current_task_name, algorithm, replay_buffer, L, step, Loss_type="value",
               total_rehearsal_steps=40000,
               ft_count=0, warnming_up=6, disable_rehearsal=False, disable_vlm_guidance=False,
               rehearsal_step=None, critic_replay_mode="mixed", fixed_rehearsal_ratio=None,
               source_critic_warmup_steps=0, guidance_mode="auto",
               rehearsal_start_ratio=0.9):
        if critic_replay_mode not in {"mixed", "target_only", "target_replace", "source_only", "source_warmup"}:
            raise ValueError(f"Unsupported critic_replay_mode: {critic_replay_mode}")
        if Loss_type == "value" or disable_rehearsal:
            if algorithm in {'raddeepmdp', 'radsac'}:
                obs, action, VLM_action, reward, next_obs, not_done, task_id, similarity = replay_buffer.sample_rad()
            else:
                obs, action, VLM_action, reward, next_obs, not_done, task_id, similarity = replay_buffer.sample()
        else:
            # obs, action, VLM_action, reward, next_obs, not_done, task_id, similarity = replay_buffer.sample()
            if rehearsal_step is None:
                rehearsal_step = step
            obs, action, VLM_action, reward, next_obs, not_done, task_id, similarity = \
                replay_buffer.sample_with_rehearsal_no_aug(L=L, step=step, current_task_name=current_task_name,
                                                           rehearsal_sample_ratio=self.get_rehearsal_ratio(
                                                               rehearsal_step,
                                                               fixed_ratio=fixed_rehearsal_ratio,
                                                               start_ratio=rehearsal_start_ratio))

        L.log('train/batch_reward', reward.mean(), step)

        # Includes the task_id argument
        critic_batch = (obs, action, reward, next_obs, not_done, task_id)
        source_mask = task_id.view(-1).long() != int(current_task_name)
        source_count = int(source_mask.sum().item())
        actor_batch_is_target_only = source_count == 0
        critic_reused_actor_batch = (
            critic_replay_mode in {"target_only", "target_replace"} and actor_batch_is_target_only
        )
        critic_replacement_count = 0
        source_warmup_active = (
            critic_replay_mode == "source_warmup"
            and rehearsal_step < source_critic_warmup_steps
        )
        if critic_replay_mode == "source_only" or source_warmup_active:
            if not getattr(self, '_source_critic_sampler_announced', False):
                print('[source-critic] direct labeled-memory sampler active; '
                      f'target_task_id={int(current_task_name)}; '
                      f'warmup_steps={int(source_critic_warmup_steps)}')
                self._source_critic_sampler_announced = True
            critic_obs, critic_action, critic_reward, critic_next_obs, \
                critic_not_done, critic_task_id = _sample_source_critic_transitions(
                    replay_buffer, current_task_name, obs.shape[0]
                )
            critic_batch = (critic_obs, critic_action, critic_reward, critic_next_obs,
                            critic_not_done, critic_task_id)
        elif critic_replay_mode == "source_warmup" and not actor_batch_is_target_only:
            critic_obs, critic_action, _, critic_reward, critic_next_obs, \
                critic_not_done, critic_task_id, _ = replay_buffer.sample_task(
                    current_task_name, n=obs.shape[0],
                    rad=algorithm in {'raddeepmdp', 'radsac'}
                )
            critic_batch = (critic_obs, critic_action, critic_reward, critic_next_obs,
                            critic_not_done, critic_task_id)
        elif critic_replay_mode == "source_warmup":
            critic_reused_actor_batch = True
        elif critic_replay_mode == "target_only" and Loss_type != "value" and \
                not disable_rehearsal and not actor_batch_is_target_only:
            critic_obs, critic_action, _, critic_reward, critic_next_obs, \
                critic_not_done, critic_task_id, _ = replay_buffer.sample_task(
                    current_task_name, rad=algorithm in {'raddeepmdp', 'radsac'}
                )
            critic_batch = (critic_obs, critic_action, critic_reward, critic_next_obs,
                            critic_not_done, critic_task_id)
        elif critic_replay_mode == "target_replace" and source_count > 0:
            replacement_obs, replacement_action, _, replacement_reward, replacement_next_obs, \
                replacement_not_done, replacement_task_id, _ = replay_buffer.sample_task(
                    current_task_name, n=source_count,
                    rad=algorithm in {'raddeepmdp', 'radsac'}
                )
            critic_obs = obs.clone()
            critic_action = action.clone()
            critic_reward = reward.clone()
            critic_next_obs = next_obs.clone()
            critic_not_done = not_done.clone()
            critic_task_id = task_id.clone()
            critic_obs[source_mask] = replacement_obs
            critic_action[source_mask] = replacement_action
            critic_reward[source_mask] = replacement_reward
            critic_next_obs[source_mask] = replacement_next_obs
            critic_not_done[source_mask] = replacement_not_done
            critic_task_id[source_mask] = replacement_task_id
            critic_batch = (critic_obs, critic_action, critic_reward, critic_next_obs,
                            critic_not_done, critic_task_id)
            critic_replacement_count = source_count

        critic_obs, critic_action, critic_reward, critic_next_obs, critic_not_done, critic_task_id = critic_batch
        actor_source_fraction = (task_id.view(-1).long() != int(current_task_name)).float().mean()
        critic_source_fraction = (critic_task_id.view(-1).long() != int(current_task_name)).float().mean()
        if (critic_replay_mode == "source_only" or source_warmup_active) and \
                critic_source_fraction.item() != 1.0:
            observed_task_ids = torch.unique(critic_task_id.view(-1).long()).detach().cpu().tolist()
            raise RuntimeError(
                "source-only critic batch contains target transitions: "
                f"target_task_id={int(current_task_name)}, observed_task_ids={observed_task_ids}"
            )
        critic_is_target_domain_only = (
            critic_replay_mode in {"target_only", "target_replace"}
            or (critic_replay_mode == "source_warmup" and not source_warmup_active)
        )
        if critic_is_target_domain_only and critic_obs.shape[0] != obs.shape[0]:
            raise RuntimeError(
                "target-domain-only critic batch size differs from actor batch size: "
                f"actor={obs.shape[0]}, critic={critic_obs.shape[0]}"
            )
        if critic_is_target_domain_only and critic_source_fraction.item() != 0.0:
            observed_task_ids = torch.unique(critic_task_id.view(-1).long()).detach().cpu().tolist()
            raise RuntimeError(
                "target-domain-only critic batch contains non-target transitions: "
                f"expected_task_id={int(current_task_name)}, observed_task_ids={observed_task_ids}"
            )
        L.log('train/critic_target_only', float(critic_is_target_domain_only), step)
        L.log('train/critic_target_replace', float(critic_replay_mode == "target_replace"), step)
        L.log('train/critic_source_only', float(critic_replay_mode == "source_only"), step)
        L.log('train/critic_source_warmup', float(source_warmup_active), step)
        L.log('train/critic_reused_actor_batch', float(critic_reused_actor_batch), step)
        L.log('train/critic_replacement_fraction', critic_replacement_count / max(1, obs.shape[0]), step)
        critic_actor_overlap = 1.0 if critic_replay_mode == "mixed" or critic_reused_actor_batch else \
            (1.0 - critic_replacement_count / max(1, obs.shape[0]) if critic_replay_mode == "target_replace" else 0.0)
        L.log('train/critic_actor_overlap_fraction', critic_actor_overlap, step)
        L.log('train/actor_source_fraction', actor_source_fraction, step)
        L.log('train/critic_source_fraction', critic_source_fraction, step)
        L.log('train/critic_batch_reward', critic_reward.mean(), step)
        self.update_critic(critic_obs, critic_action, critic_reward, critic_next_obs,
                           critic_not_done, critic_task_id, L, step)
        if algorithm in {'deepmdp', 'raddeepmdp'}:
            # The source-warmup control changes only the critic batch.
            # Keep the auxiliary model on the scheduled actor replay batch.
            auxiliary_batch = (
                (obs, action, next_obs, reward)
                if source_warmup_active
                else (critic_obs, critic_action, critic_next_obs, critic_reward)
            )
            self.update_transition_reward_model(
                *auxiliary_batch, L, step, current_task_name
            )

        if step % self.actor_update_freq == 0:
            # Includes the task_id argument
            self.update_actor_and_alpha(obs, next_obs, replay_buffer, similarity, L, step, VLM_action, action, task_id,
                                        current_task_name=current_task_name, Loss_type=Loss_type, ft_count=ft_count,
                                        warnming_up=warnming_up, disable_vlm_guidance=disable_vlm_guidance,
                                        guidance_mode=guidance_mode)

        if step % self.critic_target_update_freq == 0:
            utils.soft_update_params(
                self.critic.Q1, self.critic_target.Q1, self.critic_tau
            )
            utils.soft_update_params(
                self.critic.Q2, self.critic_target.Q2, self.critic_tau
            )
            utils.soft_update_params(
                self.critic.encoder, self.critic_target.encoder, self.encoder_tau
            )
            if getattr(self.critic, 'modal_encoder', None) is not None and \
                    getattr(self.critic_target, 'modal_encoder', None) is not None:
                utils.soft_update_params(
                    self.critic.modal_encoder, self.critic_target.modal_encoder, self.encoder_tau
                )

        if self.decoder is not None and step % self.decoder_update_freq == 0:  # decoder_type is pixel
            self.update_decoder(obs, action, next_obs, L, step)

    def save(self, model_dir, step):
        torch.save(
            self.actor.state_dict(), '%s/actor_%s.pt' % (model_dir, step)
        )
        torch.save(
            self.critic.state_dict(), '%s/critic_%s.pt' % (model_dir, step)
        )
        if self.decoder is not None:
            torch.save(
                self.decoder.state_dict(),
                '%s/decoder_%s.pt' % (model_dir, step)
            )

    def save_encoder_best(self, model_dir, episode_reward):
        save_best = False
        if episode_reward > self.best_reward_encoder:
            self.best_reward_encoder = episode_reward
            save_best = True
        if save_best:
            torch.save(
                self.actor.encoder.state_dict(), '%s/encoder_best.pt' % (model_dir)
            )
            print('----------------save encoder best model------------------')

    def save_best(self, model_dir, episode_reward, task_name):
        save_best = False
        if episode_reward > self.best_reward:
            self.best_reward = episode_reward
            save_best = True
        if save_best:
            if task_name is not None:
                torch.save(
                    self.actor.state_dict(), '%s/actor_best_%s.pt' % (model_dir, task_name)
                )
                torch.save(
                    self.critic.state_dict(), '%s/critic_best_%s.pt' % (model_dir, task_name)
                )
                print('----------------save best model------------------')
            else:
                torch.save(
                    self.actor.state_dict(), '%s/actor_best.pt' % (model_dir)
                )
                torch.save(
                    self.critic.state_dict(), '%s/critic_best.pt' % (model_dir)
                )
                print('----------------save best model------------------')

    def save_best_cl(self, model_dir, score):
        if score > self.best_cl_reward:
            self.best_cl_reward = score
            torch.save(
                self.actor.state_dict(), '%s/actor_best_cl.pt' % (model_dir)
            )
            torch.save(
                self.critic.state_dict(), '%s/critic_best_cl.pt' % (model_dir)
            )
            print('----------------save best continual model: %.2f------------------' % score)

    def save_latest(self, model_dir, task_name):
        torch.save(
            self.actor.state_dict(), '%s/actor_latest_%s.pt' % (model_dir, task_name)
        )
        torch.save(
            self.critic.state_dict(), '%s/critic_latest_%s.pt' % (model_dir, task_name)
        )

    def load(self, model_dir, step):
        self.actor.load_state_dict(
            torch.load('%s/actor_%s.pt' % (model_dir, step))
        )
        self.critic.load_state_dict(
            torch.load('%s/critic_%s.pt' % (model_dir, step))
        )
        if self.decoder is not None:
            self.decoder.load_state_dict(
                torch.load('%s/decoder_%s.pt' % (model_dir, step))
            )
        self.critic_target.load_state_dict(
            torch.load('%s/critic_%s.pt' % (model_dir, step))
        )

    def load_latest(self, model_dir, task_name):
        if isinstance(task_name, (list, tuple)):
            self._load_merged_checkpoints(model_dir, task_name, 'latest')
            return
        self.actor.load_state_dict(
            torch.load('%s/actor_latest_%s.pt' % (model_dir, task_name)), strict=False
        )
        self.critic.load_state_dict(
            torch.load('%s/critic_latest_%s.pt' % (model_dir, task_name)), strict=False
        )
        self.critic_target.load_state_dict(
            torch.load('%s/critic_latest_%s.pt' % (model_dir, task_name)), strict=False
        )

    def _average_state_dicts(self, state_dicts):
        avg_state = {}
        for key in state_dicts[0].keys():
            values = [state[key] for state in state_dicts]
            ref = values[0]
            if torch.is_floating_point(ref):
                stacked = torch.stack([v.to(self.device, dtype=torch.float32) for v in values], dim=0)
                avg_state[key] = stacked.mean(dim=0).to(dtype=ref.dtype)
            else:
                avg_state[key] = ref
        return avg_state

    def _load_merged_checkpoints(self, model_dir, task_names, checkpoint_kind):
        actor_states = []
        critic_states = []
        for task_name in task_names:
            actor_path = '%s/actor_%s_%s.pt' % (model_dir, checkpoint_kind, task_name)
            critic_path = '%s/critic_%s_%s.pt' % (model_dir, checkpoint_kind, task_name)
            actor_states.append(torch.load(actor_path, map_location=self.device))
            critic_states.append(torch.load(critic_path, map_location=self.device))

        merged_actor = self._average_state_dicts(actor_states)
        merged_critic = self._average_state_dicts(critic_states)
        self.actor.load_state_dict(merged_actor, strict=False)
        self.critic.load_state_dict(merged_critic, strict=False)
        self.critic_target.load_state_dict(merged_critic, strict=False)
        print(f'----------------load merged {checkpoint_kind} model from tasks: {task_names}------------------')

    def load_policy_mean(self, model_dirs, task_names, checkpoint='latest'):
        """Average source actor/critic checkpoints stored in separate run directories."""
        if len(model_dirs) != len(task_names):
            raise ValueError('model_dirs and task_names must have the same length')
        actor_states = []
        critic_states = []
        for model_dir, task_name in zip(model_dirs, task_names):
            nested_model_dir = os.path.join(model_dir, 'model')
            if os.path.isdir(nested_model_dir):
                model_dir = nested_model_dir
            actor_path = os.path.join(model_dir, f'actor_{checkpoint}_{task_name}.pt')
            critic_path = os.path.join(model_dir, f'critic_{checkpoint}_{task_name}.pt')
            actor_states.append(torch.load(actor_path, map_location=self.device))
            critic_states.append(torch.load(critic_path, map_location=self.device))
        merged_actor = self._average_state_dicts(actor_states)
        merged_critic = self._average_state_dicts(critic_states)
        self.actor.load_state_dict(merged_actor, strict=False)
        self.critic.load_state_dict(merged_critic, strict=False)
        self.critic_target.load_state_dict(merged_critic, strict=False)
        print(f'----------------load policy mean from {list(zip(task_names, model_dirs))}------------------')

    def load_best(self, model_dir, task_name):
        if isinstance(task_name, (list, tuple)):
            self._load_merged_checkpoints(model_dir, task_name, 'best')
            # self.actor.load_state_dict(
            #     torch.load('%s/actor_best_%s.pt' % (model_dir, task_name[0])), strict=False
            # )
            # self.critic.load_state_dict(
            #     torch.load('%s/critic_best_%s.pt' % (model_dir, task_name[0])), strict=False
            # )
            # self.critic_target.load_state_dict(
            #     torch.load('%s/critic_best_%s.pt' % (model_dir, task_name[0])), strict=False
            # )
            return
        if task_name is not None:
            self.actor.load_state_dict(
                torch.load('%s/actor_best_%s.pt' % (model_dir, task_name)), strict=False
            )
            self.critic.load_state_dict(
                torch.load('%s/critic_best_%s.pt' % (model_dir, task_name)), strict=False
            )
            self.critic_target.load_state_dict(
                torch.load('%s/critic_best_%s.pt' % (model_dir, task_name)), strict=False
            )
        else:
            self.actor.load_state_dict(
                torch.load('%s/actor_best.pt' % (model_dir)), strict=False
            )
            self.critic.load_state_dict(
                torch.load('%s/critic_best.pt' % (model_dir)), strict=False
            )
            self.critic_target.load_state_dict(
                torch.load('%s/critic_best.pt' % (model_dir)), strict=False
            )

    def load_best_cl(self, model_dir):
        self.actor.load_state_dict(
            torch.load('%s/actor_best_cl.pt' % (model_dir)), strict=False
        )
        self.critic.load_state_dict(
            torch.load('%s/critic_best_cl.pt' % (model_dir)), strict=False
        )
        self.critic_target.load_state_dict(
            torch.load('%s/critic_best_cl.pt' % (model_dir)), strict=False
        )

    def load_best_encoder(self, model_dir):
        self.actor.encoder.load_state_dict(
            torch.load('%s/encoder_best.pt' % (model_dir)), strict=False
        )
