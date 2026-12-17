import torch
from datasets import Dataset
from swanlab.integration.transformers import SwanLabCallback
from qwen_vl_utils import process_vision_info
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn import functional as F
# test_vlm.
from transformers import (
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
    AutoTokenizer
)
from torch import nn
import pandas as pd
import swanlab
import json
import csv
import os, glob, sys, time, re
from PIL import Image, ImageFont, ImageDraw
import numpy as np
from torchvision import transforms

import warnings

warnings.filterwarnings('ignore')

import os
import shutil

def clear_cache_folder(cache_dir):
    if os.path.exists(cache_dir):
        for item in os.listdir(cache_dir):
            item_path = os.path.join(cache_dir, item)
            try:
                if os.path.isfile(item_path) or os.path.islink(item_path):
                    os.unlink(item_path)
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)
            except Exception as e:
                print(f"Error deleting {item_path}: {e}")
        print(f"All contents of the cache folder '{cache_dir}' have been cleared.")
    else:
        print(f"Cache folder '{cache_dir}' does not exist.")


def find_latest_lora_checkpoint(base_dir):
    checkpoints = glob.glob(os.path.join(base_dir, "checkpoint-[0-9]*"))
    if not checkpoints:
        return None

    def sort_key(path):
        name = os.path.basename(os.path.normpath(path))
        try:
            step = int(name.split("-")[-1])
        except ValueError:
            step = -1
        return step, os.path.getmtime(path)

    return sorted(checkpoints, key=sort_key)[-1]



def default_dump(obj):
    """Convert numpy classes to JSON serializable objects."""
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


def smooth_mask(rewards: torch.Tensor, epsilon=1e-6) -> torch.Tensor:
    return torch.where(rewards < 0, epsilon, rewards)


def compute_loss_func(model_output, labels, rewards, num_items_in_batch=None):
    epsilon = 0.1
    ignore_index = -100
    logits = model_output["logits"] if isinstance(model_output, dict) else model_output[0]
    logits = logits[..., :-1, :].contiguous()
    labels = labels[..., 1:].contiguous()
    batch_size = logits.size(0)
    seq_len = logits.shape[1]

    log_probs = -nn.functional.log_softmax(logits, dim=-1)
    if labels.dim() == log_probs.dim() - 1:
        labels = labels.unsqueeze(-1)

    # Build the padding mask
    padding_mask = labels.eq(ignore_index)
    labels = torch.clamp(labels, min=0)

    # Compute NLL and smoothing losses
    nll_loss = log_probs.gather(dim=-1, index=labels)
    smoothed_loss = log_probs.sum(dim=-1, keepdim=True, dtype=torch.float32)

    # print("smoothed_loss:", smoothed_loss.shape)

    # Weight the loss by reward
    reward_mask = rewards.detach()
    reward_mask = torch.clamp(reward_mask, min=0)  # Clip negative rewards to zero
    expanded_rewards = reward_mask.unsqueeze(1).expand(-1, seq_len, -1)  # shape: [batch, seq_len, 1]
    # print("expanded_rewards:", expanded_rewards.shape)

    #  loss weighting based on rewards
    weighted_nll_loss = nll_loss * expanded_rewards  # Multiply elementwise
    weighted_smoothed_loss = smoothed_loss * expanded_rewards

    # Apply the padding mask
    weighted_nll_loss.masked_fill_(padding_mask, 0.0)
    weighted_smoothed_loss.masked_fill_(padding_mask, 0.0)

    # Normalize the loss
    num_active_elements = padding_mask.numel() - padding_mask.long().sum()
    nll_loss = weighted_nll_loss.sum() / num_active_elements
    smoothed_loss = weighted_smoothed_loss.sum() / (num_active_elements * log_probs.shape[-1])

    return (1 - epsilon) * nll_loss + epsilon * smoothed_loss


class VLAActionHeadModel(nn.Module):
    """Wrap a VLM with a small continuous-action head for VLA-style tuning."""

    def __init__(self, base_model, action_dim=2, hidden_dim=256):
        super().__init__()
        self.base_model = base_model
        self.action_head_hidden_dim = hidden_dim
        model_config = getattr(base_model, "config", None)
        text_config = getattr(model_config, "text_config", None)
        vlm_hidden = getattr(text_config, "hidden_size", None) or getattr(model_config, "hidden_size")
        self.action_head = nn.Sequential(
            nn.Linear(vlm_hidden, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            base_model = super().__getattr__("base_model")
            if hasattr(base_model, name):
                return getattr(base_model, name)
            raise

    def forward(
            self,
            input_ids=None,
            attention_mask=None,
            pixel_values=None,
            image_grid_thw=None,
            action_labels=None,
            reward_labels=None,
            **kwargs
    ):
        model_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )
        if image_grid_thw is not None:
            model_kwargs["image_grid_thw"] = image_grid_thw

        outputs = self.base_model(**model_kwargs)
        hidden = outputs.hidden_states[-1]
        pooled_index = attention_mask.long().sum(dim=1).clamp_min(1) - 1
        pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), pooled_index]
        action_pred = self.action_head(pooled)

        loss = None
        if action_labels is not None:
            action_labels = action_labels.to(action_pred.device, dtype=action_pred.dtype)
            per_sample_loss = F.mse_loss(action_pred, action_labels, reduction="none").mean(dim=-1, keepdim=True)
            if reward_labels is not None:
                reward_mask = torch.clamp(10.0 * reward_labels.to(action_pred.device, dtype=action_pred.dtype), min=0.0)
                per_sample_loss = per_sample_loss * reward_mask
            loss = per_sample_loss.mean()

        return {
            "loss": loss,
            "logits": action_pred,
            "action_pred": action_pred,
        }

    def save_pretrained(self, save_directory, **kwargs):
        os.makedirs(save_directory, exist_ok=True)
        self.base_model.save_pretrained(save_directory, **kwargs)
        torch.save(self.action_head.state_dict(), os.path.join(save_directory, "action_head.pt"))

    def gradient_checkpointing_enable(self, **kwargs):
        return self.base_model.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self):
        return self.base_model.gradient_checkpointing_disable()

    def enable_input_require_grads(self):
        if hasattr(self.base_model, "enable_input_require_grads"):
            return self.base_model.enable_input_require_grads()
        return None

    def get_input_embeddings(self):
        return self.base_model.get_input_embeddings()

    def get_output_embeddings(self):
        return self.base_model.get_output_embeddings()

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return self.base_model.prepare_inputs_for_generation(*args, **kwargs)


image_transform = transforms.Compose([
    transforms.Resize((400, 300)),
    transforms.ToTensor(),
])


def find_target_linear_names(model, num_lora_modules=-1, lora_namespan_exclude=[], verbose=True):
    linear_cls = torch.nn.modules.Linear
    embedding_cls = torch.nn.modules.Embedding
    lora_module_names = []

    for name, module in model.named_modules():
        if any(ex_keyword in name for ex_keyword in lora_namespan_exclude):
            continue
        if isinstance(module, (linear_cls, embedding_cls)):
            lora_module_names.append(name)

    if num_lora_modules > 0:
        lora_module_names = lora_module_names[-num_lora_modules:]
    if verbose:
        print(f"Found {len(lora_module_names)} lora modules: {lora_module_names}")
    return lora_module_names


class Supervised_Fine_Tuning(object):
    def __init__(self, model, lora_rank, lora_alpha, lora_dropout, target_modules, data_len=1000, device="cuda:0",
                 buffer_dir="",
                 seed=0,
                 project_name="", model_name="Qwen", use_vla_head=True, action_dim=2,
                 save_target_vlm_weights=False, overwrite_target_vlm_weights=False,
                 save_target_lora_weights=False,
                 train_batch_size=4, gradient_accumulation_steps=4):
        self.model = model
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules
        self.data_len = data_len
        self.train_data = []
        self.image_name = 1
        self.device = device
        self.buffer_dir = buffer_dir
        self.count = 0
        self.json_path = ""
        self.has_fine_tuning = False
        self.seed = seed
        self.project_name = project_name
        self.rewards_array = []
        self.model_name = model_name
        self.training_stage = "source"
        self.saved_finetuned_weights_last_train = False
        self.use_vla_head = use_vla_head
        self.action_dim = action_dim
        if train_batch_size < 1 or gradient_accumulation_steps < 1:
            raise ValueError("VLM batch size and gradient accumulation must be positive")
        self.train_batch_size = int(train_batch_size)
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        self.cost_profiler = None
        self.save_target_vlm_weights = bool(save_target_vlm_weights or overwrite_target_vlm_weights)
        self.save_target_lora_weights = bool(save_target_lora_weights)
        self.overwrite_target_vlm_weights = bool(overwrite_target_vlm_weights)
        self.target_model_count = self._find_existing_target_model_count()
        self.target_lora_count = max(self.target_model_count, self._find_existing_target_lora_count())

        self.config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=self.target_modules,
            inference_mode=False,
            r=self.lora_rank,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            bias="none",
        )
        # swanlab.login(api_key="stRwCqmnUru8byQgeEfSh")

    def set_training_stage(self, stage):
        if stage not in ("source", "target"):
            raise ValueError("training_stage must be 'source' or 'target'")
        self.training_stage = stage

    def should_save_finetuned_weights(self):
        return self.training_stage == "source" or (
            self.training_stage == "target" and self.save_target_vlm_weights
        )

    def _find_existing_target_model_count(self):
        if not self.buffer_dir or not os.path.isdir(self.buffer_dir):
            return 0
        counts = []
        for path in glob.glob(os.path.join(self.buffer_dir, "model_*")):
            name = os.path.basename(os.path.normpath(path))
            match = re.fullmatch(r"model_(\d+)", name)
            if match and os.path.isdir(path):
                counts.append(int(match.group(1)))
        return max(counts, default=0)

    def _find_existing_target_lora_count(self):
        if not self.buffer_dir or not os.path.isdir(self.buffer_dir):
            return 0
        counts = []
        for path in glob.glob(os.path.join(self.buffer_dir, "lora_*")):
            name = os.path.basename(os.path.normpath(path))
            match = re.fullmatch(r"lora_(\d+)", name)
            if match and os.path.isdir(path):
                counts.append(int(match.group(1)))
        return max(counts, default=0)

    def get_merged_model_output_path(self):
        if self.training_stage == "source":
            return os.path.join(self.buffer_dir, "model_source")
        if self.training_stage == "target":
            if self.overwrite_target_vlm_weights:
                return os.path.join(self.buffer_dir, "model_latest")
            self.target_model_count += 1
            return os.path.join(self.buffer_dir, f"model_{self.target_model_count}")
        raise ValueError(f"Unsupported training stage: {self.training_stage}")

    def get_lora_output_dir(self):
        family = "Llava-1.5" if self.model_name == "llava" else "Qwen2-VL"
        suffix = family if self.training_stage == "source" else f"{family}_target"
        return os.path.join(self.buffer_dir, "output", suffix)

    def get_latest_lora_checkpoint(self):
        return find_latest_lora_checkpoint(self.get_lora_output_dir())

    def save_fine_tuning_data(self, rgb_array, prompt, expert_action, reward, seed=0, system=""):
        image = Image.fromarray(rgb_array, 'RGB')

        # if self.image_name > self.data_len:
        #     self.image_name = 1

        # parent_path = os.path.join(self.buffer_dir, "images_{}".format(self.count))
        parent_path = os.path.join(self.buffer_dir, "images")
        try:
            os.mkdir(parent_path)
        except OSError:
            pass

        image_path = parent_path + "/{}.png".format(self.image_name)
        image.save(image_path)

        self.csv_path = os.path.join(self.buffer_dir, "{}_{}.csv".format(seed, self.count))
        self.json_path = os.path.join(self.buffer_dir, "{}_{}.json".format(seed, self.count))
        caption = self.generate_caption(expert_action)
        self.append_to_csv(system=system, prompt=prompt, image_path=image_path, caption=caption, reward=reward,
                           expert_action=expert_action,
                           csv_path=self.csv_path, json_path=self.json_path)
        #
        self.image_name = self.image_name + 1

    def generate_caption(self, expert_action):
        # if abs(expert_action[0]) <= 0.05:
        #     expert_action[0] = 0.0
        if self.model_name == "Qwen":
            caption = "action:[{:.2f}, {:.2f}]".format(expert_action[0], expert_action[1])
        elif self.model_name == "llava":
            caption = "action:[{:.2f}, {:.2f}]".format(expert_action[0], expert_action[1])
        else:
            print("no suit model in SFT")
            sys.exit()

        return caption

    def append_to_csv(self, system, prompt, image_path, caption, reward, expert_action=None,
                      csv_path='episode_rewards.csv', json_path=""):
        if self.training_stage == "target" and len(self.train_data) >= self.data_len:
            self.train_data.pop(0)
            self.rewards_array.pop(0)
        self.train_data.append([prompt, image_path, caption])
        self.train_data[-1].insert(0, system)
        action = [round(float(value), 2) for value in expert_action] if expert_action is not None else []
        if len(action) < self.action_dim:
            action = [0.0] * self.action_dim
        self.train_data[-1].extend(action[:self.action_dim])
        self.rewards_array.append(reward)

        # if not os.path.exists(csv_path):
        #     with open(csv_path, mode='w', newline='') as file:
        #         writer = csv.writer(file)

        # if len(self.train_data) == self.data_len:
        #     min_val = np.min(self.rewards_array)
        #     max_val = np.max(self.rewards_array)
        #     normalized_rewards = (self.rewards_array - min_val) / (max_val - min_val)
        #     normalized_rewards = 2 * normalized_rewards - 1
        #     normalized_rewards = np.round(normalized_rewards, 2)
        #     for i in range(len(self.train_data)):
        #         self.train_data[i].append(normalized_rewards[i])
        #
        #     with open(csv_path, mode='w', newline='') as file:
        #         writer = csv.writer(file)
        #         action_columns = [f'action_{i}' for i in range(self.action_dim)]
        #         writer.writerow(['prompt', 'image_path', 'caption'] + action_columns + ['reward_rl'])
        #         writer.writerows(self.train_data)
        #
        #     self.csv2json(csv_path, json_path)

    def reset_data(self):
        self.image_name = 1

    def create_json(self):
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, mode='w', newline='') as file:
                writer = csv.writer(file)

        rewards_array = np.asarray(self.rewards_array, dtype=np.float32)
        min_val = np.min(rewards_array)
        max_val = np.max(rewards_array)
        if max_val - min_val > 1e-8:
            normalized_rewards = (rewards_array - min_val) / (max_val - min_val)
        else:
            normalized_rewards = rewards_array

        normalized_rewards = 2 * normalized_rewards - 1
        normalized_rewards = np.round(normalized_rewards, 2)
        for i in range(len(self.train_data)):
            self.train_data[i].append(normalized_rewards[i])

        with open(self.csv_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            action_columns = [f'action_{i}' for i in range(self.action_dim)]
            writer.writerow(['system', 'prompt', 'image_path', 'caption'] + action_columns + ['reward_rl'])
            writer.writerows(self.train_data)

        self.csv2json(self.csv_path, self.json_path)

    def process_func(self, example):
        MAX_LENGTH = 9216
        conversation = example["conversations"]
        input_content = conversation[0]["value"]
        output_content = conversation[1]["value"]
        if output_content.startswith("ASSISTANT:"):
            output_content = output_content.split("ASSISTANT:", 1)[1]
        input_reward_rl_content = conversation[0]["reward_rl"]
        action_content = conversation[0].get("action", [0.0] * self.action_dim)
        file_path = example.get("image_path")
        prompt = example.get("prompt")
        if file_path is None:
            file_path = input_content.split("<|vision_start|>", 1)[1].split("<|vision_end|>", 1)[0]
        if prompt is None:
            prompt = input_content.rsplit(": <|vision_start|>", 1)[0]
        if self.model_name == "Qwen":
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": f"{file_path}",
                            "resized_height": 280,
                            "resized_width": 280,
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
                do_rescale=False,
            )
        elif self.model_name == "llava":
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": file_path,
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            text = self.processor.apply_chat_template(messages, add_generation_prompt=True)

            image = Image.open(file_path).convert("RGB")
            # max_seq_length = model.config.max_position_embeddings
            inputs = self.processor(
                text=text,
                images=image,
                padding=True,
                return_tensors="pt",
                do_rescale=False,
            )
        else:
            sys.exit()

        inputs = {key: value.tolist() for key, value in inputs.items()}
        instruction = inputs
        #
        response = self.tokenizer(f"{output_content}", add_special_tokens=False)

        #
        # print(self.tokenizer.vocab_size)
        # tokens = self.tokenizer.convert_ids_to_tokens(response["input_ids"])
        # print(tokens)
        # print("Token ID of '-':", self.tokenizer.convert_tokens_to_ids("-"))
        # print(self.tokenizer.convert_tokens_to_ids("-"))
        # print(self.tokenizer.convert_tokens_to_ids(":-"))

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            raise ValueError("The tokenizer must define a pad token for fine-tuning")
        input_ids = (
                instruction["input_ids"][0]
                + response["input_ids"]
                + [pad_token_id]
        )

        attention_mask = (
                instruction["attention_mask"][0]
                + response["attention_mask"]
                + [1]
        )
        labels = (
                [-100] * len(instruction["input_ids"][0])
                + response["input_ids"]
                + [pad_token_id]
        )
        if len(input_ids) > MAX_LENGTH:
            input_ids = input_ids[:MAX_LENGTH]
            attention_mask = attention_mask[:MAX_LENGTH]
            labels = labels[:MAX_LENGTH]

        input_ids = torch.tensor(input_ids)
        attention_mask = torch.tensor(attention_mask)
        labels = torch.tensor(labels)
        inputs['pixel_values'] = torch.tensor(inputs['pixel_values'])
        input_reward_rl_content = torch.tensor(np.array([input_reward_rl_content]))
        action_labels = torch.tensor(np.asarray(action_content, dtype=np.float32))

        res = None
        if self.model_name == "Qwen":
            inputs['image_grid_thw'] = torch.tensor(inputs['image_grid_thw']).squeeze(0)
            res = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": [labels, input_reward_rl_content],
                "pixel_values": inputs['pixel_values'],
                "image_grid_thw": inputs['image_grid_thw'],
                "action_labels": action_labels,
                "reward_labels": input_reward_rl_content
            }

        if self.model_name == "llava":
            inputs['pixel_values'] = inputs['pixel_values'].squeeze(0)
            res = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": [labels, input_reward_rl_content],
                "pixel_values": inputs['pixel_values'],
                "action_labels": action_labels,
                "reward_labels": input_reward_rl_content,
            }

        return res

    def csv2json(self, csv_path, json_path):
        # Preserve empty text fields as empty strings when reading training data.
        df = pd.read_csv(csv_path, keep_default_na=False)
        conversations = []
        for i in range(len(df)):
            action = [float(df.iloc[i][f'action_{j}']) for j in range(self.action_dim)]
            conversations.append({
                "id": f"identity_{i + 1}",
                "system": df.iloc[i]['system'] if 'system' in df.columns else "",
                "prompt": df.iloc[i]['prompt'],
                "image_path": df.iloc[i]['image_path'],
                "conversations": [
                    {
                        "from": "user",
                        "value": f"{df.iloc[i]['prompt']}: <|vision_start|>{df.iloc[i]['image_path']}<|vision_end|>",
                        "reward_rl": df.iloc[i]['reward_rl'],
                        "action": action
                    },
                    {
                        "from": "assistant",
                        "value": df.iloc[i]['caption']
                    }
                ]
            })

        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(conversations, f, ensure_ascii=False, indent=2, default=default_dump)

    def need_train(self):
        return len(self.train_data) == self.data_len

    def make_vla_data_collator(self):
        seq2seq_collator = DataCollatorForSeq2Seq(tokenizer=self.tokenizer, padding=True)

        def collate(features):
            action_labels = torch.stack([feature.pop("action_labels") for feature in features], dim=0)
            reward_labels = torch.stack([feature.pop("reward_labels") for feature in features], dim=0)
            for feature in features:
                feature.pop("labels", None)
            batch = seq2seq_collator(features)
            batch["action_labels"] = action_labels
            batch["reward_labels"] = reward_labels
            return batch

        return collate

    def make_text_data_collator(self):
        return DataCollatorForSeq2Seq(tokenizer=self.tokenizer, padding=True)

    def prepare_train_dataset(self, train_ds):
        return train_ds.map(self.process_func)

    def train_model(self, model, processor, tokenizer, model_id):
        print("-----------------Start Lora Fine-tuning using buffer--------------------")
        model.enable_input_require_grads()
        model = model.train()
        peft_model = get_peft_model(model, self.config)
        if self.cost_profiler is not None:
            total_parameters = sum(p.numel() for p in peft_model.parameters())
            trainable_parameters = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
            self.cost_profiler.record_event(
                "vlm_finetune_parameterization",
                details={
                    "total_parameters": int(total_parameters),
                    "trainable_parameters": int(trainable_parameters),
                    "trainable_fraction": trainable_parameters / max(1, total_parameters),
                    "lora_rank": self.lora_rank,
                    "lora_alpha": self.lora_alpha,
                    "lora_dropout": self.lora_dropout,
                    "target_modules": self.target_modules,
                },
            )
        peft_model.print_trainable_parameters()
        model.is_parallelizable = True
        model.model_parallel = True
        # print("text!!!!")
        # sys.exit()

        self.processor = processor
        self.tokenizer = tokenizer

        # cache_dir = "/home/xcm/LLM_M/my_cache/{}".format(self.seed)
        # cache_dir = "/data1/zaiduhome/xiacanming/LM_F/my_cache"
        cache_dir = "/store/xcm/LM_Multi/my_cache"
        # cache_dir = "/data3/xcm/save/my_cache/{}".format(self.seed)
        train_ds = Dataset.from_json(self.json_path, cache_dir=cache_dir)
        # train_ds = Dataset.from_json(self.json_path, cache_dir=None)
        
        train_dataset = self.prepare_train_dataset(train_ds)
        #
        self.count = self.count + 1

        # experiment_name = "carla-seed:{}-count:{}".format(self.seed, self.count)
        # print("experiment_name:", experiment_name)
        # logs_dir = self.buffer_dir + "/logs"
        # project_name = self.project_name
        # swanlab_callback = SwanLabCallback(
        #     # logdir=logs_dir,
        #     # mode="local",
        #     project=project_name,
        #     experiment_name=experiment_name,
        #     config={
        #         "train_data_number": len(self.train_data),
        #         "lora_rank": self.lora_rank,
        #         "lora_alpha": self.lora_alpha,
        #         "lora_dropout": self.lora_dropout,
        #     },
        # )

        base_lr = 1e-4
        output_dir = self.get_lora_output_dir()
        train_args = TrainingArguments(
            output_dir= output_dir,
            per_device_train_batch_size=self.train_batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            logging_steps=10,  # Logging interval in steps
            num_train_epochs=2,  # Number of training epochs
            save_steps=10,  # Checkpoint interval in steps
            save_total_limit=1,  # Keep one checkpoint to save space
            overwrite_output_dir=True,
            lr_scheduler_type="cosine",  #
            learning_rate=base_lr,  # Learning rate
            save_on_each_node=True,
            gradient_checkpointing=True,
            report_to="none",
            label_names=["labels"]
        )
        # Configure Trainer
        if self.use_vla_head:
            train_model = VLAActionHeadModel(peft_model, action_dim=self.action_dim).to(self.device)
            data_collator = self.make_vla_data_collator()
            trainer = Trainer(
                model=train_model,
                args=train_args,
                train_dataset=train_dataset,
                data_collator=data_collator,
                # callbacks=[swanlab_callback],
            )
        else:
            trainer = Trainer(
                model=peft_model,
                args=train_args,
                train_dataset=train_dataset,
                data_collator=self.make_text_data_collator(),
                # callbacks=[swanlab_callback],
                # compute_loss_func=compute_loss_func,
            )
        trainer.train()
        if self.cost_profiler is not None:
            self.cost_profiler.record_event(
                "vlm_finetune_steps",
                details={
                    "trainer_global_steps": int(trainer.state.global_step),
                    "epochs": float(trainer.state.epoch or 0.0),
                    "training_samples": len(train_dataset),
                    "per_device_batch_size": int(train_args.per_device_train_batch_size),
                    "gradient_accumulation_steps": int(train_args.gradient_accumulation_steps),
                    "effective_batch_size_per_device": int(
                        train_args.per_device_train_batch_size * train_args.gradient_accumulation_steps
                    ),
                    "learning_rate": float(train_args.learning_rate),
                    "lr_scheduler_type": str(train_args.lr_scheduler_type),
                },
            )

        # swanlab.finish()
        print("------------------This fine-tuning is over, the count is {}--------------------".format(self.count))

        base_dir = output_dir
        self.lora_weight_path = find_latest_lora_checkpoint(base_dir)
        if self.lora_weight_path is None:
            print("No checkpoint directory found after fine-tuning.")
            sys.exit()
        if self.use_vla_head and hasattr(trainer.model, "action_head"):
            torch.save(trainer.model.action_head.state_dict(), os.path.join(base_dir, "action_head.pt"))
            vla_meta = {
                "use_vla_head": True,
                "action_dim": self.action_dim,
                "action_head_hidden_dim": getattr(trainer.model, "action_head_hidden_dim", 256),
            }
            with open(os.path.join(base_dir, "vla_meta.json"), "w", encoding="utf-8") as f:
                json.dump(vla_meta, f, ensure_ascii=False, indent=2)

        # Merge the adapter trained in this round exactly once.  The VLA
        # wrapper keeps the PEFT model in ``base_model``; text-only training
        # uses the PEFT model directly.
        trained_peft_model = trainer.model.base_model if self.use_vla_head else trainer.model
        if self.training_stage == "target" and self.save_target_lora_weights:
            self.target_lora_count += 1
            target_lora_dir = os.path.join(self.buffer_dir, f"lora_{self.target_lora_count}")
            trained_peft_model.save_pretrained(target_lora_dir)
            if self.use_vla_head and hasattr(trainer.model, "action_head"):
                torch.save(trainer.model.action_head.state_dict(), os.path.join(target_lora_dir, "action_head.pt"))
                shutil.copy2(os.path.join(base_dir, "vla_meta.json"), os.path.join(target_lora_dir, "vla_meta.json"))
            print(f"---------------Target LoRA adapter saved to {target_lora_dir}---------------")
        merged_model = trained_peft_model.merge_and_unload()
        if self.should_save_finetuned_weights():
            lora_model_output_path = self.get_merged_model_output_path()
            merge_started_at = time.perf_counter()
            merged_model.save_pretrained(lora_model_output_path, max_shard_size="2048MB", safe_serialization=True)
            if self.use_vla_head and hasattr(trainer.model, "action_head"):
                torch.save(trainer.model.action_head.state_dict(), os.path.join(lora_model_output_path, "action_head.pt"))
                shutil.copy2(os.path.join(base_dir, "vla_meta.json"), os.path.join(lora_model_output_path, "vla_meta.json"))
            if self.cost_profiler is not None:
                self.cost_profiler.record_duration(
                    "vlm_merged_model_save",
                    time.perf_counter() - merge_started_at,
                    details={
                        "training_stage": self.training_stage,
                        "path": lora_model_output_path,
                        "target_model_count": self.target_model_count,
                    },
                )
            print(f"---------------Merged VLM weights saved to {lora_model_output_path}---------------")
        else:
            print("---------------Target stage: keep LoRA checkpoint only: {}----------------".format(self.lora_weight_path))
        self.saved_finetuned_weights_last_train = True

        # self.tokenizer.save_pretrained(lora_model_output_path)
        # self.processor.save_pretrained(lora_model_output_path)

        self.train_data.clear()
        self.rewards_array.clear()
        self.has_fine_tuning = True
        del trainer
        torch.cuda.empty_cache()
        clear_cache_folder(cache_dir)
        return merged_model
















