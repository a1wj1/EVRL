import sys
import torch.nn as nn
from PIL import Image, ImageFont, ImageDraw
import numpy as np
# from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor, GenerationConfig
from transformers import LlavaForConditionalGeneration 
from qwen_vl_utils import process_vision_info
import os, torch, glob, json, re
from agent.SFT_dmc import Supervised_Fine_Tuning
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from env_ids import walker_INSTRUCTIONS, quadruped_INSTRUCTIONS, manipulator_INSTRUCTIONS, mixed_2d_INSTRUCTIONS
import torch.nn.functional as F
from huggingface_hub import snapshot_download


class VLM_Agent(object):
    def __init__(self, domain_name="walker", device="cuda:0", res_dir="", data_len=1000, buffer_dir="", seed=0,
                 project_name="", algorithm="", model_name="Qwen", ft=False, weight_path=""):
        self.domain_name = domain_name
        self.device = device
        self.res_dir = res_dir
        self.buffer_dir = buffer_dir
        self.model_name = model_name
        self.algorithm = algorithm
        self.ft = ft
        self.weight_path = weight_path
        self.has_fine_tuning = False  # Whether fine-tuning has run at least once
        # Each newly trained adapter is merged by the SFT layer immediately.
        # Inference must never merge it again.
        self.one_time = False
        #
        if self.domain_name == "walker":
            self.last_action = "[0, 0, 0, 0, 0, 0]"
            self.last_action_res = [0, 0, 0, 0, 0, 0]
        elif self.domain_name == "manipulator":
            self.last_action = "[0, 0, 0, 0]"
            self.last_action_res = [0, 0, 0, 0]
        elif self.domain_name == "quadruped":
            self.last_action = "[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]"
            self.last_action_res = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        elif self.domain_name == "mixed_2d":
            self.last_action = "[0, 0]"
            self.last_action_res = [0, 0]
        else:
            print("no such domain!")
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
        self.target_modules = ['down_proj', 'o_proj', 'q_proj', 'up_proj', 'k_proj', 'gate_proj'] # qwen2.5

        # self.target_modules = ['down_proj', 'o_proj', 'q_proj', 'up_proj', 'k_proj', 'gate_proj'] # qwen2.5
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
        rgb_array, system, statement = self.get_prompt(obs, task)
        output_text, visual_feature, task_feature = self.predict_after_fine_tuning(rgb_array, system, statement)
        reason = output_text
        len_res = len(output_text.splitlines())
        self.first_1 = True
        self.first_2 = True
        action_res = self._parse_action_text(output_text)
        if action_res is None:
            print("error action:", output_text)
            action_res = self.last_action_res
        action = json.dumps(action_res)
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
            if self.domain_name == "walker":
                if type(action_res) is float or len(action_res) != 6:
                    print("len error action_res", action_res)
                    action_res = self.last_action_res
            elif self.domain_name == "manipulator":
                if type(action_res) is float or len(action_res) != 4:
                    print("len error action_res", action_res)
                    action_res = self.last_action_res
            elif self.domain_name == "quadruped":
                if type(action_res) is float or len(action_res) != 12:
                    print("len error action_res", action_res)
                    action_res = self.last_action_res
            elif self.domain_name == "mixed_2d":
                if type(action_res) is float or len(action_res) != 2:
                    print("len error action_res", action_res)
                    action_res = self.last_action_res
        except:
            action_res = self.last_action_res

        self.last_action_res = action_res

        return action_res, visual_feature, task_feature

    def _parse_action_text(self, output_text):
        """Return the first complete action in the model output without later text overwriting it."""
        if output_text is None:
            return None
        expected_dim = len(self.last_action_res)
        text = str(output_text)
        patterns = (
            r"\baction\s*:\s*\[([^\]]+)\]",
            r"\[([^\]]+)\]",
            r"\baction\s*:\s*([^\r\n]+)",
        )
        number_pattern = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
        for pattern in patterns:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                numbers = re.findall(number_pattern, match.group(1))
                if len(numbers) != expected_dim:
                    continue
                values = [float(value) for value in numbers]
                if np.all(np.isfinite(values)):
                    return values
        return None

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
            # print("raw_visual_features shape:", raw_visual_features.shape)
            # print("pixel_values shape:", inputs["pixel_values"].shape)
            # print("image_grid_thw:", inputs["image_grid_thw"])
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
        if self.domain_name == "walker":
            system = "You are the control system of the walk robot in DMControl. You have three tasks, " \
                     "namely stand, walk and run. You need to output the corresponding format of actions " \
                     "based on the input image according to the specific task. "
            statement = "Your specific task is {}. Generate the movement command to {} based solely on this visual input. " \
                        "Output ONLY in this exact format:action:[t1, t2, t3, t4, t5, t6]".format(task,
                                                                                                 walker_INSTRUCTIONS[
                                                                                                     task])

        elif self.domain_name == "manipulator":
            system = "You are the control system of the manipulator robot in DMControl. You have four tasks, " \
                     "namely bring_ball, insert_ball, bring_peg and insert_peg. You need to output the corresponding " \
                     "format of actions based on the input image according to the specific task. "
            statement = "Your specific task is {}. Generate the movement command to {} based solely on this visual input. " \
                        "Output ONLY in this exact format:action:[t1, t2, t3, t4]".format(task, manipulator_INSTRUCTIONS[task])

        elif self.domain_name == "quadruped":
            system = "You are the control system of the quadruped robot in DMControl. You have four tasks, " \
                     "namely walk, run, escape and fetch. You need to output the corresponding " \
                     "format of actions based on the input image according to the specific task. "
            statement = "Your specific task is {}. Generate the movement command to {} based solely on this visual input. " \
                        "Output ONLY in this exact format:action:[t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12]".format(task, quadruped_INSTRUCTIONS[task])

        elif self.domain_name == "mixed_2d":
            system = "You are the control system for 2D-action DMControl tasks. " \
                     "You must output exactly two continuous control values based on the current task and image."
            statement = "Your specific task is {}. Generate the movement command to {} based solely on this visual input. " \
                        "Output ONLY in this exact format:action:[t1, t2]".format(task, mixed_2d_INSTRUCTIONS[task])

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
