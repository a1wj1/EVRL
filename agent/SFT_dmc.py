import torch
from datasets import Dataset
from swanlab.integration.transformers import SwanLabCallback
from qwen_vl_utils import process_vision_info
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn import functional as F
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
import os, glob, sys
from PIL import Image, ImageFont, ImageDraw
import numpy as np
from torchvision import transforms
import shutil

import warnings

warnings.filterwarnings('ignore')

def clear_cache_folder(cache_dir):
    if os.path.exists(cache_dir):
        # Iterate over directory entries
        for item in os.listdir(cache_dir):
            item_path = os.path.join(cache_dir, item)
            try:
                if os.path.isfile(item_path) or os.path.islink(item_path):
                    os.unlink(item_path)  # Remove files and symbolic links
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)  # Remove subdirectories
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
    """Replace negative rewards with small positive values near zero, preserving shape [batch, 1]."""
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
    reward_mask = torch.clamp(reward_mask, min=0)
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


image_transform = transforms.Compose([
    transforms.Resize((280, 280)),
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
                 buffer_dir="", seed=0,
                 project_name="", model_name="Qwen", task="", algorithm=""):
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
        self.task = task
        self.algorithm = algorithm
        self.training_stage = "source"
        self.saved_finetuned_weights_last_train = False

        # Configure LoRA
        self.config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=self.target_modules,
            inference_mode=False,  # Training mode
            r=self.lora_rank,  # LoRA rank
            lora_alpha=self.lora_alpha,  # LoRA alpha (LoRA scaling parameter)
            lora_dropout=self.lora_dropout,  # Dropout ratio
            bias="none",
        )
        # swanlab.login(api_key="stRwCqmnUru8byQgeEfSh")

    def set_training_stage(self, stage):
        if stage not in ("source", "target"):
            raise ValueError("training_stage must be 'source' or 'target'")
        self.training_stage = stage

    def should_save_finetuned_weights(self):
        return self.training_stage == "source"

    def get_lora_output_dir(self):
        suffix = "Qwen2-VL" if self.training_stage == "source" else "Qwen2-VL_target"
        return os.path.join(self.buffer_dir, "output", suffix)

    def get_latest_lora_checkpoint(self):
        return find_latest_lora_checkpoint(self.get_lora_output_dir())

    def save_fine_tuning_data(self, rgb_array, prompt, expert_action, reward, seed=0, system=""):
        rgb_array = rgb_array.astype(np.uint8)  # Cast to uint8
        # Convert the NumPy array to a PIL image
        image = Image.fromarray(rgb_array, 'RGB')
        # image = image.resize((400, 300))

        if self.image_name > self.data_len:  # Store up to self.data_len images, then overwrite from index 1
            self.image_name = 1

        parent_path = os.path.join(self.buffer_dir, "images")
        image_path = parent_path + "/{}.png".format(self.image_name)
        image.save(image_path)

        self.csv_path = os.path.join(self.buffer_dir, "{}.csv".format(seed))
        self.json_path = os.path.join(self.buffer_dir, "{}.json".format(seed))
        caption = self.generate_caption(expert_action)
        self.append_to_csv(system=system, prompt=prompt, image_path=image_path, caption=caption, reward=reward,
                           csv_path=self.csv_path, json_path=self.json_path)
        #
        self.image_name = self.image_name + 1

    def generate_caption(self, expert_action):
        # print("expert_action:", expert_action)
        if self.task == "walker":
            caption = "action:[{:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}]".format(
                expert_action[0], expert_action[1], expert_action[2],
                expert_action[3], expert_action[4], expert_action[5]
            )
        elif self.task == "manipulator":
            caption = "action:[{:.2f}, {:.2f}, {:.2f}, {:.2f}]".format(
                expert_action[0], expert_action[1], expert_action[2],
                expert_action[3]
            )
        elif self.task == "quadruped":
            caption = "action:[{:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}, {:.2f}]".format(
                expert_action[0], expert_action[1], expert_action[2],
                expert_action[3], expert_action[4], expert_action[5],
                expert_action[6], expert_action[7], expert_action[8],
                expert_action[9], expert_action[10], expert_action[11]
            )
        elif self.task == "mixed_2d":
            caption = "action:[{:.2f}, {:.2f}]".format(
                expert_action[0], expert_action[1]
            )    
        else:
            print("No task in SFT_mujoco")
            sys.exit()

        # print("caption:", caption)
        return caption

    def append_to_csv(self, system, prompt, image_path, caption, reward, csv_path='episode_rewards.csv', json_path=""):
        if self.training_stage == "target" and len(self.train_data) >= self.data_len:
            self.train_data.pop(0)  # Drop the oldest record
            self.rewards_array.pop(0)
        self.rewards_array.append(reward)
        # Keep prompt, image_path and caption aligned regardless of their index in train_data
        self.train_data.append([system, prompt, image_path, caption])  # Add a record

        # # Create the file if missing
        # if not os.path.exists(filename):
        #     with open(filename, mode='w', newline='') as file:
        #         writer = csv.writer(file)
        #
        # if len(self.train_data) == self.data_len:  # Save only when full
        #     # Normalize rewards
        #     min_val = np.min(self.rewards_array)
        #     max_val = np.max(self.rewards_array)
        #     normalized_rewards = (self.rewards_array - min_val) / (max_val - min_val)
        #     normalized_rewards = 2 * normalized_rewards - 1
        #     normalized_rewards = np.round(normalized_rewards, 2)
        #     for i in range(len(self.train_data)):
        #         self.train_data[i].append(normalized_rewards[i])
        #
        #     # Append records
        #     with open(filename, mode='w', newline='') as file:
        #         writer = csv.writer(file)
        #         writer.writerow(['prompt', 'image_path', 'caption', 'reward_rl'])  # Write the header
        #         writer.writerows(self.train_data)  # Write the records
        #
        #     # Convert to JSON
        #     self.csv2json(filename, json_path)

    def reset_data(self):
        self.image_name = 1

    def create_json(self):
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, mode='w', newline='') as file:
                writer = csv.writer(file)

        # Normalize rewards
        min_val = np.min(self.rewards_array)
        max_val = np.max(self.rewards_array)
        # Check whether normalization is needed
        if max_val - min_val > 1e-8:
            normalized_rewards = (self.rewards_array - min_val) / (max_val - min_val)
        else:
            normalized_rewards = (self.rewards_array - min_val) / (max_val + 1e-8)
            # print(normalized_rewards)

        normalized_rewards = 2 * normalized_rewards - 1
        normalized_rewards = np.round(normalized_rewards, 2)
        for i in range(len(self.train_data)):
            self.train_data[i].append(normalized_rewards[i])

        # Append records
        with open(self.csv_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['system', 'prompt', 'image_path', 'caption', 'reward_rl'])  # Write the header
            writer.writerows(self.train_data)  # Write the records

        # Convert to JSON
        self.csv2json(self.csv_path, self.json_path)

    def process_func(self, example):
        MAX_LENGTH = 9216
        conversation = example["conversations"]
        input_content = conversation[0]["value"]
        output_content = conversation[1]["value"]
        input_reward_rl_content = conversation[0]["reward_rl"]
        file_path = example.get("image_path")
        prompt = example.get("prompt")
        system = example.get("system", "")
        if file_path is None:
            file_path = input_content.split("<|vision_start|>", 1)[1].split("<|vision_end|>", 1)[0]
        if prompt is None:
            prompt = input_content.rsplit(": <|vision_start|>", 1)[0]
        image = Image.open(file_path).convert("RGB")
        image = image.resize((280, 280))
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            },
        ]

        if self.model_name == "Qwen":
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )  # Get the text
            image_inputs, video_inputs = process_vision_info(messages)  # Get preprocessed data
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
                do_rescale=False,
            )
        elif self.model_name == "llava":
            text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
            # max_seq_length = model.config.max_position_embeddings
            inputs = self.processor(
                text=text,
                images=image,
                padding=True,
                return_tensors="pt",
                do_rescale=False,
            )
        else:
            print("No model in SFT_mujoco")
            sys.exit()

        # Convert tensors to lists for concatenation
        inputs = {key: value.tolist() for key, value in inputs.items()}
        instruction = inputs  # Save the instruction inputs
        #
        response = self.tokenizer(f"{output_content}", add_special_tokens=False)

        #
        # print(self.tokenizer.vocab_size)
        # tokens = self.tokenizer.convert_ids_to_tokens(response["input_ids"])
        # print(tokens)
        # print("Token ID of '-':", self.tokenizer.convert_tokens_to_ids("-"))
        # print(self.tokenizer.convert_tokens_to_ids("-"))  # Print 12 (original value)
        # print(self.tokenizer.convert_tokens_to_ids(":-"))  # Print another value such as 256

        # Concatenate instruction and response input_ids
        input_ids = (
                instruction["input_ids"][0]  # Instruction tokens
                + response["input_ids"]  # Response tokens
                + [self.tokenizer.pad_token_id]  # Append a padding token
        )

        # Build the attention mask
        attention_mask = (
                instruction["attention_mask"][0]  # Instruction mask
                + response["attention_mask"]  # Response mask
                + [1]  # padding mask
        )
        # Build labels (-100 excludes tokens from the loss)
        labels = (
                [-100] * len(instruction["input_ids"][0])  # Exclude instruction tokens from the loss
                + response["input_ids"]  # Compute loss only on response tokens
                + [self.tokenizer.pad_token_id]  # padding labels
        )
        if len(input_ids) > MAX_LENGTH:  # Truncate the sequence
            input_ids = input_ids[:MAX_LENGTH]
            attention_mask = attention_mask[:MAX_LENGTH]
            labels = labels[:MAX_LENGTH]

        input_ids = torch.tensor(input_ids)
        attention_mask = torch.tensor(attention_mask)
        labels = torch.tensor(labels)
        inputs['pixel_values'] = torch.tensor(inputs['pixel_values'])
        input_reward_rl_content = torch.tensor(np.array([input_reward_rl_content]))

        # Collect the outputs
        res = None
        if self.model_name == "Qwen":
            inputs['image_grid_thw'] = torch.tensor(inputs['image_grid_thw']).squeeze(0)
            res = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": [labels, input_reward_rl_content],
                "pixel_values": inputs['pixel_values'],
                "image_grid_thw": inputs['image_grid_thw']
            }

        if self.model_name == "llava":
            inputs['pixel_values'] = inputs['pixel_values'].squeeze(0)
            res = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": [labels, input_reward_rl_content],
                "pixel_values": inputs['pixel_values'],
            }

        return res

    def csv2json(self, csv_path, json_path):
        # Load the CSV file
        df = pd.read_csv(csv_path)
        conversations = []
        # Add conversation data
        for i in range(len(df)):
            conversations.append({
                "id": f"identity_{i + 1}",
                "system": df.iloc[i]['system'] if 'system' in df.columns else "",
                "prompt": df.iloc[i]['prompt'],
                "image_path": df.iloc[i]['image_path'],
                "conversations": [
                    {
                        "from": "user",
                        "value": f"{df.iloc[i]['prompt']}: <|vision_start|>{df.iloc[i]['image_path']}<|vision_end|>",
                        "reward_rl": df.iloc[i]['reward_rl']
                    },
                    {
                        "from": "assistant",
                        "value": df.iloc[i]['caption']
                    }
                ]
            })

        # Save as JSON
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(conversations, f, ensure_ascii=False, indent=2, default=default_dump)

    def need_train(self):
        return len(self.train_data) == self.data_len
 
    def train_model(self, model, processor, tokenizer, model_id):
        # Fine-tune after collecting data_len records, then clear the buffer
        print("-----------------Start Lora Fine-tuning using buffer--------------------")
        model.enable_input_require_grads()  # Call this method when gradient checkpointing is enabled
        model = model.train()
        # Build the LoRA model from the latest model weights
        peft_model = get_peft_model(model, self.config)

        peft_model.is_parallelizable = True
        peft_model.model_parallel = True
        peft_model.print_trainable_parameters()

        # Update the processor and tokenizer
        self.processor = processor  # Used by self.process_func
        self.tokenizer = tokenizer  # Used by self.process_func

        # Prepare the dataset
        # cache_dir = "/store/xcm/LM_Multi/my_cache/{}".format(self.seed)
        cache_dir = "/store/xcm/LM_Multi/my_cache"
        # cache_dir ="/data3/xcm/save/my_cache"
        train_ds = Dataset.from_json(self.json_path, cache_dir=cache_dir)
        train_dataset = train_ds.map(self.process_func)
        #
        self.count = self.count + 1

        # Configure SwanLab for the current scenario
        # experiment_name = self.algorithm + "-" + self.task + "-seed:{}-count:{}".format(self.seed, self.count)
        # print("experiment_name:", experiment_name)
        # logs_dir = self.buffer_dir + "/logs"
        # project_name = self.project_name
        # swanlab_callback = SwanLabCallback(
        #     # Adjust for the model and hardware
        #     # logdir=logs_dir,
        #     # mode="local",  # Use local logging if uploads are slow
        #     project=project_name,
        #     experiment_name=experiment_name,
        #     config={
        #         "train_data_number": len(self.train_data),
        #         "lora_rank": self.lora_rank,
        #         "lora_alpha": self.lora_alpha,
        #         "lora_dropout": self.lora_dropout,
        #     },
        # )

        # Configure training
        # base_lr = 2e-4
        # train_args = TrainingArguments(
        #     output_dir=self.buffer_dir + "/output/Qwen2-VL",
        #     # output_dir=self.buffer_dir + "/output/Qwen2-VL_{}".format(self.count),
        #     per_device_train_batch_size=4,  # Batch size per device (e.g. 16 samples per GPU or CPU)
        #     gradient_accumulation_steps=4,
        #     logging_steps=10,  # Logging interval in steps
        #     num_train_epochs=2,  # Number of training epochs
        #     save_steps=10,  # Checkpoint interval in steps
        #     save_total_limit=1,  # Keep one checkpoint to save space
        #     overwrite_output_dir=True,
        #     lr_scheduler_type="cosine",  #
        #     learning_rate=base_lr,  # Learning rate
        #     save_on_each_node=True,
        #     gradient_checkpointing=True,
        #     report_to="none",
        # ) 

        base_lr = 1e-4
        output_dir = self.get_lora_output_dir()
        train_args = TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=4,  # Batch size per device (e.g. 16 samples per GPU or CPU)
            gradient_accumulation_steps=4,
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
        )

        # Configure the Trainer
        trainer = Trainer(
            model=peft_model,
            args=train_args,
            train_dataset=train_dataset,
            data_collator=DataCollatorForSeq2Seq(tokenizer=self.tokenizer, padding=True),
            # callbacks=[swanlab_callback],
            compute_loss_func=compute_loss_func,
        )
        # Start training
        trainer.train()

        # Call swanlab.finish() before changing experiment_name
        # swanlab.finish()
        print("------------------This fine-tuning is over, the count is {}--------------------".format(self.count))
        base_dir = output_dir
        self.lora_weight_path = glob.glob(os.path.join(base_dir, "checkpoint-[0-9]*"))
        if self.lora_weight_path:
            self.lora_weight_path = find_latest_lora_checkpoint(base_dir)
        else:
            print("未找到符合条件的 checkpoint 文件夹")
            sys.exit()
        # Merge this round's trained in-memory adapter exactly once.
        merged_model = peft_model.merge_and_unload()
        if self.should_save_finetuned_weights():
            lora_model_output_path = self.buffer_dir + "/model_source"
            merged_model.save_pretrained(lora_model_output_path, max_shard_size="2048MB", safe_serialization=True)
        else:
            print("---------------Target stage: skip merged model save; keep LoRA checkpoint only: {}----------------".format(self.lora_weight_path))
        self.saved_finetuned_weights_last_train = True
        print("---------------合并权重完成!!!----------------")
        
        # Clear after each training run
        self.train_data.clear()
        self.rewards_array.clear()
        # Set to True after the first fine-tuning run
        self.has_fine_tuning = True
        torch.cuda.empty_cache()
        # clear_cache_folder(cache_dir)
        return merged_model
