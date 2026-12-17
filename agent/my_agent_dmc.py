# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.nn import init
import agent.data_augs as rad
import utils_mt as utils
from agent.my_sac_ae import Actor, Critic, weight_init, LOG_FREQ
from agent.transition_model import make_transition_model
from agent.decoder import make_decoder
from torch.distributions import MultivariateNormal, kl_divergence
from torch.nn import functional as F
import copy
from math import exp


class DeepmdpAgent(object):
    """Implementation of Visual Reinforcement Learning with Residual Action"""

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
            vlm_loss_weight=5.0,
            data_augs=''
    ):
        self.reconstruction = False
        if decoder_type == 'reconstruction':
            decoder_type = 'pixel'
            self.reconstruction = True
        self.device = device
        self.discount = discount
        self.critic_tau = critic_tau
        self.encoder_tau = encoder_tau
        self.vlm_loss_weight = float(vlm_loss_weight)
        self.actor_update_freq = actor_update_freq
        self.critic_target_update_freq = critic_target_update_freq
        self.decoder_update_freq = decoder_update_freq
        self.decoder_type = decoder_type
        self.data_augs = data_augs
        self.image_size = obs_shape[-1]
        self.augs_funcs = {}
        self.best_reward = -1e10
        self.best_rewards = {}  # per-task best reward for parallel training
        self.best_reward_encoder = -1e10

        aug_to_func = {
            'crop': rad.random_crop,
            'grayscale': rad.random_grayscale,
            'cutout': rad.random_cutout,
            'cutout_color': rad.random_cutout_color,
            'flip': rad.random_flip,
            'rotate': rad.random_rotation,
            'rand_conv': rad.random_convolution,
            'color_jitter': rad.random_color_jitter,
            'translate': rad.random_translate,
            'no_aug': rad.no_aug,
        }

        for aug_name in self.data_augs.split('-'):
            assert aug_name in aug_to_func, 'invalid data aug string'
            self.augs_funcs[aug_name] = aug_to_func[aug_name]

        self.actor = Actor(
            obs_shape, action_shape, hidden_dim, encoder_type,
            encoder_feature_dim, actor_log_std_min, actor_log_std_max,
            num_layers, num_filters, encoder_stride
        ).to(device)

        self.critic = Critic(
            obs_shape, action_shape, hidden_dim, encoder_type,
            encoder_feature_dim, num_layers, num_filters, encoder_stride
        ).to(device)

        self.critic_target = Critic(
            obs_shape, action_shape, hidden_dim, encoder_type,
            encoder_feature_dim, num_layers, num_filters, encoder_stride
        ).to(device)

        self.critic_target.load_state_dict(self.critic.state_dict())

        self.transition_model = make_transition_model(
            transition_model_type, encoder_feature_dim, action_shape
        ).to(device)

        self.reward_decoder = nn.Sequential(
            nn.Linear(encoder_feature_dim + action_shape[0], 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 1)).to(device)

        decoder_params = list(self.transition_model.parameters()) + list(self.reward_decoder.parameters())

        # tie encoders between actor and critic
        self.actor.encoder.copy_conv_weights_from(self.critic.encoder)

        self.log_alpha = torch.tensor(np.log(init_temperature)).to(device)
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
            decoder_params += list(self.decoder.parameters())

        self.decoder_optimizer = torch.optim.Adam(
            decoder_params,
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

        self.log_alpha_optimizer = torch.optim.Adam(
            [self.log_alpha], lr=alpha_lr, betas=(alpha_beta, 0.999)
        )

        self.train()
        self.critic_target.train()

    def train(self, training=True):
        self.training = training
        self.actor.train(training)
        self.critic.train(training)
        if self.decoder is not None:
            self.decoder.train(training)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def select_action(self, obs):
        with torch.no_grad():
            obs = torch.FloatTensor(obs).to(self.device)
            obs = obs.unsqueeze(0)
            mu, _, _, _ = self.actor(
                obs, compute_pi=False, compute_log_pi=False
            )
            return mu.cpu().data.numpy().flatten()

    def sample_action(self, obs):
        if obs.shape[-1] != self.image_size:
            obs = utils.center_crop_image(obs, self.image_size)
        with torch.no_grad():
            obs = torch.FloatTensor(obs).to(self.device)
            obs = obs.unsqueeze(0)
            mu, pi, _, _ = self.actor(obs, compute_log_pi=False)
            return pi.cpu().data.numpy().flatten()

    def update_critic(self, obs, action, reward, next_obs, not_done, L, step):
        with torch.no_grad():
            _, policy_action, log_pi, _ = self.actor(next_obs)
            target_Q1, target_Q2 = self.critic_target(next_obs, policy_action)
            target_V = torch.min(target_Q1,
                                 target_Q2) - self.alpha.detach() * log_pi
            target_Q = reward + (not_done * self.discount * target_V)

        # get current Q estimates
        current_Q1, current_Q2 = self.critic(obs, action, detach_encoder=False)
        critic_loss = F.mse_loss(current_Q1,
                                 target_Q) + F.mse_loss(current_Q2, target_Q)
        L.log('train_critic/loss', critic_loss, step)

        # Optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        self.critic.log(L, step)

    def generalized_sigmoid(self, x):
        """
        Generalized logistic sigmoid: y_min + (y_max - y_min) / (1 + exp(-k * (x - x0)))

        Parameters:
            x: Input tensor
            k: Steepness (equivalent to 1/T)
            x0: Midpoint where the sigmoid equals 0.5
            y_min: Lower limit as x approaches negative infinity
            y_max: Upper limit as x approaches positive infinity
        Returns:
            Tensor in (y_min, y_max)
        """
        k = 10.0  # 1 / 0.02
        x0 = 0.0
        y_min = 0.1  # Minimum 0.1
        y_max = 0.2  # Maximum 0.2
        return y_min + (y_max - y_min) / (1.0 + torch.exp(-k * (x - x0)))

    def update_actor_and_alpha(self, obs, next_obs, task_id, VLM_action, similarity, L=None, step=None,
                               replay_buffer=None,
                               update_alpha=True, Loss_type="value", current_task_name="",
                               ft_count=0, warnming_up=3, disable_vlm_guidance=False):
        # detach encoder, so we don't update it with the actor loss
        _, pi, log_pi, log_std = self.actor(obs, detach_encoder=True)
        actor_Q1, actor_Q2 = self.critic(obs, pi, detach_encoder=True)

        actor_Q = torch.min(actor_Q1, actor_Q2)
        actor_loss = (self.alpha.detach() * log_pi - actor_Q).mean()
  
        if disable_vlm_guidance:
            pass 
        elif Loss_type == "loss":
            vlm_loss = F.mse_loss(pi, VLM_action)
            if ft_count >= warnming_up:
                actor_loss += 0.5 * vlm_loss
        elif Loss_type == "similarity" or Loss_type == "expert":
            vlm_loss = F.mse_loss(pi, VLM_action, reduction='none')
            L.log(f'train_actor/{current_task_name}/vlm_loss_1', vlm_loss.mean(), step)

            with torch.no_grad():
                vlm_Q1, vlm_Q2 = self.critic(obs, VLM_action, detach_encoder=True)
                vlm_Q = torch.min(vlm_Q1, vlm_Q2).squeeze(-1)
                pi_Q = actor_Q.squeeze(-1)
                Q_adv = vlm_Q - pi_Q
                L.log(f'train_actor/{current_task_name}/Q_relu', torch.relu(Q_adv).mean(), step)
                L.log(f'train_actor/{current_task_name}/Q_adv', Q_adv.mean(), step)
                L.log(f'train_actor/{current_task_name}/Q_adv_positive_ratio', (Q_adv > 0).float().mean(), step)

                q_margin = 0.00
                vlm_credibility = torch.sigmoid((Q_adv - q_margin) / 0.02)
                vlm_credibility = vlm_credibility * (Q_adv > q_margin).float()
                vlm_credibility = vlm_credibility.unsqueeze(-1)
                L.log(f'train_actor/{current_task_name}/Q_adv_margin_ratio', (Q_adv > q_margin).float().mean(), step)
                L.log(f'train_actor/{current_task_name}/vlm_credibility', vlm_credibility.mean(), step)

                sim = similarity.detach()
                if sim.dim() == 1:
                    sim = sim.unsqueeze(-1)
                L.log(f'train_actor/{current_task_name}/similarity', sim.mean(), step)

            if ft_count > warnming_up:
                weighted_vlm_loss = self.vlm_loss_weight * sim * vlm_credibility.detach()
                vlm_loss = weighted_vlm_loss * vlm_loss
                actor_loss += vlm_loss.mean()

            L.log(f'train_actor/{current_task_name}/vlm_loss_2', vlm_loss.mean(), step)
        else:
            pass

        L.log('train_actor/loss', actor_loss, step)
        L.log('train_actor/target_entropy', self.target_entropy, step)
        entropy = 0.5 * log_std.shape[1] * (1.0 + np.log(2 * np.pi)
                                            ) + log_std.sum(dim=-1)
        L.log('train_actor/entropy', entropy.mean(), step)

        # optimize the actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self.actor.log(L, step)

        self.log_alpha_optimizer.zero_grad()

        h = self.critic.encoder(obs, detach=True)
        next_h = self.critic.encoder(next_obs, detach=True)

        pred_next_latent_mu, pred_next_latent_sigma = self.transition_model(
            torch.cat([h, VLM_action], dim=1)
        )
        if pred_next_latent_sigma is None:
            pred_next_latent_sigma = torch.ones_like(pred_next_latent_mu)

        diff = (pred_next_latent_mu - next_h.detach()) / pred_next_latent_sigma
        vlm_transition_loss = (0.5 * diff.pow(2) + torch.log(pred_next_latent_sigma)).mean(dim=-1)  # (B,)
        vlm_transition_loss = vlm_transition_loss * 10
        L.log(f'train_actor/{current_task_name}/vlm_transition_loss', vlm_transition_loss.mean(), step)
        target = vlm_transition_loss.mean().detach()
        L.log(f'train_actor/{current_task_name}/target', target, step)
        alpha_target = 0.3 / (1 + torch.exp(-30 * (target.detach() - 0.3)))
        L.log(f'train_actor/{current_task_name}/alpha_target', alpha_target, step)

        alpha_loss = (self.alpha * (-log_pi - self.target_entropy).detach()).mean()
        L.log(f'train_actor/{current_task_name}/alpha_loss', alpha_loss, step)
        L.log('train_alpha/value', self.alpha, step)
        alpha_loss.backward()
        self.log_alpha_optimizer.step()

    def update_transition_reward_model(self, obs, action, next_obs, reward, L, step):
        h = self.critic.encoder(obs)
        pred_next_latent_mu, pred_next_latent_sigma = self.transition_model(torch.cat([h, action], dim=1))
        if pred_next_latent_sigma is None:
            pred_next_latent_sigma = torch.ones_like(pred_next_latent_mu)

        next_h = self.critic.encoder(next_obs)
        diff = (pred_next_latent_mu - next_h.detach()) / pred_next_latent_sigma
        loss = torch.mean(0.5 * diff.pow(2) + torch.log(pred_next_latent_sigma))
        L.log('train_ae/transition_loss', loss, step)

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

    def get_rehearsal_ratio(self, current_step, total_steps=30000, init_steps=0):
        ratio = max(0, 1.0 * (1.0 - current_step / 30000))
        return ratio

    def update(self, current_task_name, algorithm, replay_buffer, L, step, Loss_type="value",
               total_rehearsal_steps=40000,
               ft_count=0, warnming_up=6, disable_rehearsal=False, disable_vlm_guidance=False,
               critic_replay_mode="mixed"):
        if critic_replay_mode not in {"mixed", "target_only", "target_replace"}:
            raise ValueError(f"Unsupported critic_replay_mode: {critic_replay_mode}")

        if Loss_type == "value" or Loss_type == "loss" or disable_rehearsal:
            if algorithm == "deepmdp" or algorithm == "sac":
                obs, action, VLM_action, reward, next_obs, not_done, task_id, similarity = replay_buffer.sample()
            else:
                obs, action, VLM_action, reward, next_obs, not_done, task_id, similarity = replay_buffer.sample_raddeepmdp(
                    self.augs_funcs)
        else:
            obs, action, VLM_action, reward, next_obs, not_done, task_id, similarity = \
                replay_buffer.sample_with_rehearsal(L=L, aug_funcs=self.augs_funcs,
                                                    step=step, current_task_name=current_task_name,
                                                    rehearsal_sample_ratio=self.get_rehearsal_ratio(step))
        L.log('train/batch_reward', reward.mean(), step)

        critic_batch = (obs, action, reward, next_obs, not_done, task_id)
        source_mask = task_id.view(-1).long() != int(current_task_name)
        source_count = int(source_mask.sum().item())
        actor_batch_is_target_only = source_count == 0
        critic_reused_actor_batch = (
            critic_replay_mode in {"target_only", "target_replace"} and actor_batch_is_target_only
        )
        critic_replacement_count = 0
        if critic_replay_mode == "target_only" and \
                Loss_type not in {"value", "loss"} and not disable_rehearsal and \
                not actor_batch_is_target_only:
            if not hasattr(replay_buffer, "sample_task_raddeepmdp"):
                raise RuntimeError(
                    "target_only critic training requires task-filtered replay sampling"
                )
            critic_aug_funcs = None if algorithm in {"deepmdp", "sac"} else self.augs_funcs
            critic_obs, critic_action, _, critic_reward, critic_next_obs, \
                critic_not_done, critic_task_id, _ = replay_buffer.sample_task_raddeepmdp(
                    current_task_name, critic_aug_funcs
                )
            critic_batch = (critic_obs, critic_action, critic_reward, critic_next_obs,
                            critic_not_done, critic_task_id)
        elif critic_replay_mode == "target_replace" and source_count > 0:
            critic_aug_funcs = None if algorithm in {"deepmdp", "sac"} else self.augs_funcs
            replacement_obs, replacement_action, _, replacement_reward, replacement_next_obs, \
                replacement_not_done, replacement_task_id, _ = replay_buffer.sample_task_raddeepmdp(
                    current_task_name, critic_aug_funcs, n=source_count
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
        critic_is_target_domain_only = critic_replay_mode in {"target_only", "target_replace"}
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
        L.log('train/critic_reused_actor_batch', float(critic_reused_actor_batch), step)
        L.log('train/critic_replacement_fraction', critic_replacement_count / max(1, obs.shape[0]), step)
        critic_actor_overlap = 1.0 if critic_replay_mode == "mixed" or critic_reused_actor_batch else \
            (1.0 - critic_replacement_count / max(1, obs.shape[0]) if critic_replay_mode == "target_replace" else 0.0)
        L.log('train/critic_actor_overlap_fraction', critic_actor_overlap, step)
        L.log('train/actor_source_fraction', actor_source_fraction, step)
        L.log('train/critic_source_fraction', critic_source_fraction, step)
        L.log('train/critic_batch_reward', critic_reward.mean(), step)
        self.update_critic(critic_obs, critic_action, critic_reward, critic_next_obs, critic_not_done, L, step)
        self.update_transition_reward_model(critic_obs, critic_action, critic_next_obs, critic_reward, L, step)

        if step % self.actor_update_freq == 0:
            self.update_actor_and_alpha(obs, next_obs, task_id, VLM_action, similarity,
                                        L, step, replay_buffer, Loss_type=Loss_type,
                                        current_task_name=current_task_name,
                                        ft_count=ft_count, warnming_up=warnming_up,
                                        disable_vlm_guidance=disable_vlm_guidance)

        if step % self.critic_target_update_freq == 0:
            utils.soft_update_params(
                self.critic.Q1, self.critic_target.Q1, self.critic_tau
            )
            utils.soft_update_params(
                self.critic.Q2, self.critic_target.Q2, self.critic_tau
            )
            utils.soft_update_params(
                self.critic.encoder, self.critic_target.encoder,
                self.encoder_tau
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
        if task_name is not None:
            prev_best = self.best_rewards.get(task_name, -1e10)
            if episode_reward > prev_best:
                self.best_rewards[task_name] = episode_reward
                save_best = True
        else:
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
                print('----------------save best model for %s: %.2f------------------' % (task_name, episode_reward))
            else:
                torch.save(
                    self.actor.state_dict(), '%s/actor_best.pt' % (model_dir)
                )
                torch.save(
                    self.critic.state_dict(), '%s/critic_best.pt' % (model_dir)
                )
                print('----------------save best model------------------')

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

    def load_best(self, model_dir, task_name):
        print("task_name:", task_name)
        if isinstance(task_name, (list, tuple)):
            # self._load_merged_checkpoints(model_dir, task_name, 'best')
            self.actor.load_state_dict(
                torch.load('%s/actor_best_%s.pt' % (model_dir, task_name[0])), strict=False
            )
            self.critic.load_state_dict(
                torch.load('%s/critic_best_%s.pt' % (model_dir, task_name[0])), strict=False
            )
            self.critic_target.load_state_dict(
                torch.load('%s/critic_best_%s.pt' % (model_dir, task_name[0])), strict=False
            )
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

    def load_best_encoder(self, model_dir):
        self.actor.encoder.load_state_dict(
            torch.load('%s/encoder_best.pt' % (model_dir)), strict=False
        )
