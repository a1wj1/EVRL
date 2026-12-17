import sys
import torch.nn as nn
from PIL import Image, ImageFont, ImageDraw
import numpy as np
# from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor, GenerationConfig
from transformers import LlavaForConditionalGeneration
from qwen_vl_utils import process_vision_info
import os, torch, glob, json, re
from agent.SFT_atari import Supervised_Fine_Tuning
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from env_ids import atari_freeway_INSTRUCTIONS
import torch.nn.functional as F


# ALE/Freeway-v5 exposes the minimal Discrete(3) action set in this order.
# Keep the parser and prompt tied to this single definition so that the VLM
# surrogate dimensions match the environment indices used by argmax decoding.
FREEWAY_ACTION_ORDER = ("NOOP", "UP", "DOWN")
FREEWAY_ACTION_TO_VECTOR = {
    name: [int(i == index) for i in range(len(FREEWAY_ACTION_ORDER))]
    for index, name in enumerate(FREEWAY_ACTION_ORDER)
}


class VLM_Agent(object):
    def __init__(self, domain_name="atari_freeway", device="cuda:0", res_dir="", data_len=1000, buffer_dir="", seed=0,
                 project_name="", algorithm="", model_name="Qwen", ft=False, weight_path=""):
        self.domain_name = domain_name
        self.device = device
        self.res_dir = res_dir
        self.buffer_dir = buffer_dir
        self.model_name = model_name
        self.algorithm = algorithm
        self.ft = ft
        self.weight_path = weight_path
        self.cost_profiler = None
        self.has_fine_tuning = False  # Whether fine-tuning has run at least once
        # Each newly trained adapter is merged by the SFT layer immediately.
        # Inference must never merge it again.
        self.one_time = False
        #
        if self.domain_name == "atari_freeway":
            self.last_action = "[1, 0, 0]"
            self.last_action_res = [1, 0, 0]
        else:
            print("system prompt error!")
            sys.exit()

        # default: Load the init model on the available device(s)
        if self.model_name == "Qwen":
            # print("use Qwen2-VL-7B-Instruct")
            # self.model_id = "Qwen/Qwen2-VL-7B-Instruct"
            # self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            #     self.model_id,
            #     torch_dtype=torch.bfloat16,  # torch.float16
            #     device_map=self.device,
            # )
            # print("use Qwen2-VL-2B-Instruct")
            # self.model_id = "Qwen/Qwen2-VL-2B-Instruct"
            # self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            #     self.model_id,
            #     torch_dtype=torch.float16,  # torch.float16
            #     device_map=self.device,
            # )
            print("use Qwen2.5-VL-3B-Instruct")
            self.model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.weight_path if self.ft and self.weight_path else self.model_id,
                torch_dtype=torch.bfloat16,  # torch.float16
                device_map=self.device,
                trust_remote_code=True
            )
            self.processor = AutoProcessor.from_pretrained(self.model_id)

        elif self.model_name == "llava":
            print("use llava-1.5-7b-hf")
            self.model_id = "llava-hf/llava-1.5-7b-hf"
            self.model = LlavaForConditionalGeneration.from_pretrained(
                self.model_id,
                torch_dtype=torch.bfloat16,
                device_map=self.device
            )
            self.processor = AutoProcessor.from_pretrained(self.model_id, use_fast=False)
        else:
            print("None model!!!")
            sys.exit()

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, use_fast=False, trust_remote_code=True)
        # Additional
        self.tokenizer.add_tokens(["-"])
        if self.model_name == "llava":
            self.model.resize_token_embeddings(len(self.tokenizer))  # Required step

        #
        self.first_time = True
        self.first_1 = True
        self.first_2 = True

        #
        self.lora_rank = 128
        self.lora_alpha = 256
        self.lora_dropout = 0.05
        # target_modules=['qkv', 'down_proj', 'mlp.0', 'v_proj', 'attn.proj', 'o_proj', 'q_proj', 'up_proj', 'fc2', 'fc1', 'mlp.2', 'gate_proj', 'k_proj', 'lm_head'],
        self.target_modules = ['down_proj', 'o_proj', 'q_proj', 'up_proj', 'k_proj', 'gate_proj'] # qwen2.5

        self.fine_agent = Supervised_Fine_Tuning(model=self.model, lora_rank=self.lora_rank, lora_alpha=self.lora_alpha,
                                                 lora_dropout=self.lora_dropout, target_modules=self.target_modules,
                                                 data_len=data_len,
                                                 device=device, buffer_dir=buffer_dir, seed=seed,
                                                 project_name=project_name, model_name=model_name,
                                                 task=self.domain_name, algorithm=self.algorithm)
        # for name, module in self.model.named_modules():
        #     if isinstance(module, torch.nn.Linear):
        #         print(name)
        #
        vision_hidden_size = self.model.visual.config.hidden_size  # e.g. 1280
        language_hidden_size = self.model.config.hidden_size  # e.g. 3584

        # Project visual features into language space for task-guided attention
        self.vis_proj = nn.Linear(vision_hidden_size, language_hidden_size, bias=False)

        # Learnable temperature initialized to 0.1, preferably constrained to [0.05, 1.0]
        self.temperature = nn.Parameter(torch.tensor(0.1))

    def get_prompt(self, vlm_obs, task):
        rgb_array = vlm_obs.astype(np.uint8)  # Cast to uint8

        system, statement = self.get_task_description(task)

        return rgb_array, system, statement

    def save_fine_tuning_data(self, vlm_obs, task, RL_action, reward, seed):
        rgb_array, system, statement = self.get_prompt(vlm_obs, task)
        self.fine_agent.save_fine_tuning_data(
            rgb_array, statement, RL_action, reward, seed, system=system
        )

    def create_json(self):
        self.fine_agent.create_json()

    def reset_data(self):
        self.fine_agent.reset_data()

    def set_training_stage(self, stage):
        self.fine_agent.set_training_stage(stage)

    def set_cost_profiler(self, profiler):
        self.cost_profiler = profiler

    # Run this function only once
    def train_model(self):
        trained_model = self.fine_agent.train_model(self.model, self.processor, self.tokenizer, self.model_id)
        if trained_model is not None:
            self.model = trained_model
        if self.fine_agent.saved_finetuned_weights_last_train:
            self.has_fine_tuning = self.fine_agent.has_fine_tuning
            # SFT returns an already merged model; inference must not load the
            # same adapter again.
            self.one_time = False

    # Ensure train_model runs only once
    def need_train(self):
        return self.fine_agent.need_train()

    def get_ft_count(self):
        return self.fine_agent.count

    def reset_ft_count(self):
        self.fine_agent.count = 0

    def set_ft_count(self, count):
        self.fine_agent.count = int(count)

    def select_action(self, obs, time_step=0, seed=0, task=""):
        inference_started_at = self.cost_profiler.timer_start() if self.cost_profiler is not None else None
        rgb_array, system, statement = self.get_prompt(obs, task)
        output_text, visual_feature, task_feature = self.predict_after_fine_tuning(rgb_array, system, statement)
        reason = output_text
        len_res = len(output_text.splitlines())
        self.first_1 = True
        self.first_2 = True
        try:
            action_res = self._parse_action_text(output_text)
            action = json.dumps(action_res)
            parsed_successfully = True
        except Exception:
            print("error action:", output_text)
            action_res = self.last_action_res
            action = json.dumps(action_res)
            parsed_successfully = False

        self.last_action = action

        vlm_log_filepath = os.path.join(self.res_dir, f"{task}_vlm_log.txt")
        eval_log_txt_formatter = "[step]:{step},\n[statement]:{statement},\n[action]:{action}" \
                                 "\n[reason]:{reason}\n----------------\n "
        to_write = eval_log_txt_formatter.format(step=time_step,
                                                 statement=statement,
                                                 action=action,
                                                 reason=reason
                                                 )

        with open(vlm_log_filepath, "a") as f:
            f.write(to_write)

        # Action dimensions may be incorrect before fine-tuning
        try:
            if type(action_res) is float or len(action_res) != 3:
                print("len error action_res", action_res)
                action_res = self.last_action_res
        except:
            action_res = self.last_action_res

        self.last_action_res = action_res

        if self.cost_profiler is not None:
            total_s = self.cost_profiler.timer_elapsed(inference_started_at)
            self.cost_profiler.record_vlm_inference(
                total_s=total_s, step=time_step, task=task,
                action_mode='text', parsed_successfully=parsed_successfully,
            )
            self.cost_profiler.record_duration('vlm_inference', total_s, emit_event=False)

        return action_res, visual_feature, task_feature

    def get_visual_task_feat(self, inputs):
        """
        Extract visual and task features.

        Visual features combine global average pooling, global max pooling and task-guided attention.
        Task features use the language model hidden state at the last valid token.

        The Qwen2.5-VL visual encoder output size (vision_hidden_size) differs from
              the language model output size (language_hidden_size).
              Task-Guided Attention requires a shared projection space for the dot product.
        """
        with torch.no_grad():
            # A. Extract visual features
            # Output shape: [N_patches, vision_hidden_size], e.g. [N, 1280]
            raw_visual_features = self.model.visual(
                inputs["pixel_values"],
                grid_thw=inputs["image_grid_thw"],
            ).float()
            # B. Extract language features
            outputs = self.model.language_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                output_hidden_states=True,
            )
            # Select the last valid token to exclude padding
            # hidden_states[-1] shape: [B, seq_len, language_hidden_size]
            last_hidden = outputs.hidden_states[-1].float()  # [B, seq_len, D_lang]

            # Find the last non-padding token in each sample
            # attention_mask: 1 marks a valid token and 0 marks padding
            seq_lengths = inputs["attention_mask"].sum(dim=1) - 1  # [B]
            batch_size = last_hidden.size(0)
            task_feature = last_hidden[
                torch.arange(batch_size, device=last_hidden.device), seq_lengths
            ]  # [B, D_lang]
            task_feature = task_feature.squeeze(0)  # Single sample: [D_lang]

            # C. Align dimensions
            # Project visual and language features into a shared space for task-guided attention
            # Define self.vis_proj = nn.Linear(vision_hidden_size, language_hidden_size) in __init__
            # Assume the projection is already defined
            if hasattr(self, "vis_proj") and self.vis_proj.in_features == raw_visual_features.shape[-1]:
                visual_for_attn = self.vis_proj(raw_visual_features)
            else:
                visual_for_attn = raw_visual_features

            # D. Aggregate features
            # 1. Global average pooling smooths the background and preserves overall semantics
            avg_pool = raw_visual_features.mean(dim=0)  # [D_vis]

            # 2. Global max pooling captures salient local details such as fine scratches
            max_pool, _ = raw_visual_features.max(dim=0)  # [D_vis]

            # E. Fuse features
            avg_norm = F.normalize(avg_pool, p=2, dim=-1)  # [D_vis]
            max_norm = F.normalize(max_pool, p=2, dim=-1)  # [D_vis]

            visual_feature = torch.cat([avg_norm, max_norm], dim=-1)
            # Normalize the full vector downstream
            visual_feature = F.normalize(visual_feature, p=2, dim=-1)  # [3840]
            task_feature = F.normalize(task_feature, p=2, dim=-1)  # [D_lang]

            return visual_feature, task_feature

    def _parse_action_text(self, action_text):
        if action_text is None:
            raise ValueError("empty action")
        text = str(action_text).strip()
        tagged = re.search(r"\baction\s*:\s*(\[[^\]]+\]|[^\r\n]+)", text, flags=re.IGNORECASE)
        if tagged is not None:
            text = tagged.group(1).strip()
        else:
            bracketed = re.search(r"\[[^\]]+\]", text)
            if bracketed is not None:
                text = bracketed.group(0)

        symbolic_action = text.upper()
        if symbolic_action in FREEWAY_ACTION_TO_VECTOR:
            return FREEWAY_ACTION_TO_VECTOR[symbolic_action].copy()

        bare_triplet = re.fullmatch(
            r"\s*([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)\s*,\s*"
            r"([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)\s*,\s*"
            r"([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)\s*",
            text,
        )
        if bare_triplet:
            return [float(x) for x in bare_triplet.groups()]

        candidates = [text]
        first_open = text.find("[")
        if first_open >= 0:
            first_close = text.find("]", first_open)
            if first_close >= 0:
                candidates.append(text[first_open:first_close + 1])
            candidates.append(text[first_open:].rstrip("]} \n\t") + "]")

        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, list) and len(parsed) == 3:
                    return [float(x) for x in parsed]
            except Exception:
                pass

        number_matches = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", text)
        if len(number_matches) == 3:
            values = [float(x) for x in number_matches]
            if np.all(np.isfinite(values)):
                return values
        raise ValueError(f"cannot parse action: {action_text}")

    def predict_after_fine_tuning(self, rgb_array, system, statement):
        image = Image.fromarray(rgb_array, 'RGB')
        image = image.resize((280, 280))
        messages = [
            {
                "role": "system",
                "content": system
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image
                    },
                    {"type": "text", "text": statement},
                ],
            },
        ]

        # Preparation for inference
        if self.model_name == "Qwen":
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
            )
        elif self.model_name == "llava":
            text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self.processor(images=image, text=text, return_tensors='pt')

        else:
            print("None model!!!")
            sys.exit()

        inputs = inputs.to(self.device)

        # Inference: Generation of the output
        if self.has_fine_tuning:
            # Load merged weights once after successful fine-tuning
            if self.one_time is True:
                # ------------------- Method 1 ---------------------
                base_dir = self.fine_agent.get_lora_output_dir()
                self.lora_weight_path = glob.glob(os.path.join(base_dir, "checkpoint-[0-9]*"))
                if self.lora_weight_path:
                    self.lora_weight_path = self.lora_weight_path[-1]  # Latest checkpoint
                    # print(f"Found checkpoint directory: {self.lora_weight_path}")
                else:
                    print("未找到符合条件的 checkpoint 文件夹")
                    sys.exit()
                eval_peft_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    target_modules=self.target_modules,
                    inference_mode=True,  #
                    r=self.lora_rank,  # LoRA rank
                    lora_alpha=self.lora_alpha,  # LoRA alpha (LoRA scaling parameter)
                    lora_dropout=self.lora_dropout,  # Dropout ratio
                    bias="none",
                )
                latest_lora_weight_path = self.fine_agent.get_latest_lora_checkpoint()
                if latest_lora_weight_path is not None:
                    self.lora_weight_path = latest_lora_weight_path
                peft_model = PeftModel.from_pretrained(self.model, model_id=self.lora_weight_path,
                                                       config=eval_peft_config)
                self.model = peft_model.merge_and_unload()

                # ------------------- Method 2 ---------------------
                # lora_model_output_path = self.buffer_dir + "/model"
                # self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                #     lora_model_output_path,
                #     torch_dtype=torch.float16,  # torch.float16
                #     device_map=self.device,
                # )
                # ---------------------------------------------------
                # Tokenizer and processor remain unchanged across LoRA runs, so reuse the base model versions.
                # self.processor = AutoProcessor.from_pretrained(lora_model_output_path)
                # self.tokenizer = AutoTokenizer.from_pretrained(lora_model_output_path, use_fast=False, trust_remote_code=True)
                print("load peft_model one time after every updated fine-tuning model!!!")
                self.one_time = False

        self.model = self.model.eval()
        if self.model_name == "Qwen":
            generated_ids = self.model.generate(**inputs, max_new_tokens=128, do_sample=True,
                                                temperature=0.7, top_p=0.8)

            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            output_text = output_text[0]  # Qwen -specific

        elif self.model_name == "llava":
            eos_token_id = self.tokenizer.eos_token_id
            pad_token_id = self.tokenizer.pad_token_id
            if pad_token_id is None:
                pad_token_id = eos_token_id
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
            )
            generated_ids = generated_ids[:, inputs["input_ids"].shape[1]:]
            output_text = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()
        else:
            print("None model!!!")
            sys.exit()

        visual_feature, task_feature = self.get_visual_task_feat(inputs)

        return output_text, visual_feature, task_feature

    def get_task_description(self, task):
        if self.domain_name == "atari_freeway":
            system = "You are the control system of a chicken in the Atari Freeway. " \
                     "Your objective is to cross the busy highway safely. " \
                     "You must navigate the chicken across multiple lanes of traffic " \
                     "to reach the top of the screen and score points. Analyze the traffic lanes in the image and: " \
                     "(1) identify vehicles moving in each lane (speed and position); " \
                     "(2) determine the safest lane to cross (avoiding collisions); " \
                     "and (3) output action-vector dimensions in the ALE environment order " \
                     "[NOOP, UP, DOWN]. Output three real-valued action scores in that order; " \
                     "they are not probabilities and need not be one-hot or sum to one. " \
                     "The environment executes the action with the largest score."
            statement = "Your specific mode is {} in Atari Freeway. Your task is to {} " \
                        "The format of your output is: \naction:[t1, t2, t3]".format(task, atari_freeway_INSTRUCTIONS[task])
        else:
            print("system prompt error!")
            sys.exit()

        return system, statement

    def update_cached_features(self, cached_images, task=""):
        """
        Recompute visual features for all cached images in batches using the fine-tuned VLM.
        :param cached_images: list of rgb_array (list of np arrays, shape [H, W, 3])
        :return: list of cls_tokens (each [2048])
        """
        # 1. Prepare batched inputs
        image = Image.fromarray(cached_images, 'RGB')
        system, statement = self.get_task_description(task)

        # 2. Use the same processor as predict_after_fine_tuning for batch inputs
        if self.model_name == "Qwen":
            # Process image batches with the Qwen processor
            messages = [
                {
                    "role": "system",
                    "content": system
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": image
                        },
                        {"type": "text", "text": statement},
                    ],
                },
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
            )
        else:
            raise ValueError("Unsupported model")

        # 3. Move to the GPU and enable evaluation mode
        inputs = inputs.to(self.device)

        #
        if self.has_fine_tuning:
            # Load merged weights once after successful fine-tuning
            if self.one_time is True:
                # ------------------- Method 1 ---------------------
                base_dir = self.fine_agent.get_lora_output_dir()
                self.lora_weight_path = glob.glob(os.path.join(base_dir, "checkpoint-[0-9]*"))
                if self.lora_weight_path:
                    self.lora_weight_path = self.lora_weight_path[-1]  # Latest checkpoint
                    # print(f"Found checkpoint directory: {self.lora_weight_path}")
                else:
                    print("未找到符合条件的 checkpoint 文件夹")
                    sys.exit()
                eval_peft_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    target_modules=self.target_modules,
                    inference_mode=True,  #
                    r=self.lora_rank,  # LoRA rank
                    lora_alpha=self.lora_alpha,  # LoRA alpha (LoRA scaling parameter)
                    lora_dropout=self.lora_dropout,  # Dropout ratio
                    bias="none",
                )
                latest_lora_weight_path = self.fine_agent.get_latest_lora_checkpoint()
                if latest_lora_weight_path is not None:
                    self.lora_weight_path = latest_lora_weight_path
                peft_model = PeftModel.from_pretrained(self.model, model_id=self.lora_weight_path,
                                                       config=eval_peft_config)
                self.model = peft_model.merge_and_unload()
                self.model = self.model.eval()
                # ------------------- Method 2 ---------------------
                # lora_model_output_path = self.buffer_dir + "/model"
                # self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                #     lora_model_output_path,
                #     torch_dtype=torch.float16,  # torch.float16
                #     device_map=self.device,
                # )
                # ---------------------------------------------------
                # Tokenizer and processor remain unchanged across LoRA runs, so reuse the base model versions.
                # self.processor = AutoProcessor.from_pretrained(lora_model_output_path)
                # self.tokenizer = AutoTokenizer.from_pretrained(lora_model_output_path, use_fast=False, trust_remote_code=True)
                print("load peft_model one time after every updated fine-tuning model!!!")
                self.one_time = False

        visual_feature, task_feature = self.get_visual_task_feat(inputs)

        return visual_feature, task_feature
