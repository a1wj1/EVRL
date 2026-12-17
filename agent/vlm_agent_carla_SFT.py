import sys
import torch.nn as nn
from PIL import Image, ImageFont, ImageDraw
import numpy as np
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2VLForConditionalGeneration, AutoTokenizer, \
    AutoProcessor, GenerationConfig
from transformers import LlavaForConditionalGeneration
from qwen_vl_utils import process_vision_info
import os, torch, glob, json, time, re, gc
from agent.SFT_carla import Supervised_Fine_Tuning
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
import torch.nn.functional as F


class VLAActionHead(nn.Module):
    def __init__(self, hidden_dim, action_dim=2, head_hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, head_hidden_dim),
            nn.ReLU(),
            nn.Linear(head_hidden_dim, action_dim),
            nn.Tanh(),
        )

    def forward(self, hidden_state):
        return self.net(hidden_state)


class VLM_Agent(object):
    def __init__(self, device="cuda:0", res_dir="", data_len=1000, buffer_dir="", seed=0,
                 project_name="", model_name="Qwen", ft=False, weight_path="",
                 action_mode="auto", save_target_vlm_weights=False, save_target_lora_weights=False,
                 overwrite_target_vlm_weights=False,
                 qwen_backbone="3b", visual_pool_mode="avg_max",
                 reset_target_vlm_to_source_each_round=False,
                 prompt_with_ego_state=False):
        self.device = device
        self.res_dir = res_dir
        self.buffer_dir = buffer_dir
        self.model_name = model_name
        self.cost_profiler = None
        self.has_fine_tuning = False  # Whether fine-tuning has run at least once
        # Newly trained adapters are merged by SFT, never lazily in inference.
        self.one_time = False
        self.ft = ft
        self.action_mode = action_mode
        self.prompt_with_ego_state = bool(prompt_with_ego_state)
        self.reset_target_vlm_to_source_each_round = bool(reset_target_vlm_to_source_each_round)
        self.initial_weight_path = weight_path
        if visual_pool_mode not in {"avg_max", "avg", "max"}:
            raise ValueError(f"Unsupported visual pooling mode: {visual_pool_mode}")
        self.visual_pool_mode = visual_pool_mode
        self.force_text_generation = action_mode == "text"
        self.use_vla_head = action_mode != "text"
        if self.reset_target_vlm_to_source_each_round and self.use_vla_head:
            raise ValueError("Source-reset VLM fine-tuning currently supports --vlm_action_mode text only")
        self.action_dim = 2
        self.action_head_hidden_dim = 256
        self.action_head = None
        self.vla_meta = {}
        if qwen_backbone not in {"2b", "3b"}:
            raise ValueError(f"Unsupported Qwen backbone: {qwen_backbone}")
        self.qwen_backbone = qwen_backbone
        self.model_id = (
            "Qwen/Qwen2-VL-2B-Instruct"
            if qwen_backbone == "2b"
            else "Qwen/Qwen2.5-VL-3B-Instruct"
        )
        
        # default: Load the init model on the available device(s)
        if self.model_name == "Qwen":
            model_class = (
                Qwen2VLForConditionalGeneration
                if self.qwen_backbone == "2b"
                else Qwen2_5_VLForConditionalGeneration
            )
            model_path = weight_path if self.ft and weight_path else self.model_id
            if self.ft:
                self.model = model_class.from_pretrained(
                    model_path,
                    torch_dtype=torch.bfloat16,
                    device_map=self.device,
                    trust_remote_code=True
                )
                print(f"load finetuning_model one time: {model_path}")
            else:
                print(f"use {self.model_id}")
                self.model = model_class.from_pretrained(
                    model_path,
                    torch_dtype=torch.bfloat16,  # torch.float16
                    device_map=self.device,
                    trust_remote_code=True
                )
            self.processor = AutoProcessor.from_pretrained(self.model_id)

        elif self.model_name == "llava":
            self.model_id = "llava-hf/llava-1.5-7b-hf"
            model_path = weight_path if self.ft and weight_path else self.model_id
            print(f"use llava model: {model_path}")
            self.model = LlavaForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map=self.device
            )
            self.processor = AutoProcessor.from_pretrained(self.model_id, use_fast=False)
        else:
            print("None model!!!")
            sys.exit()

        # Keep SFT tokenization and online inference on the exact same vocabulary.
        self.tokenizer = self.processor.tokenizer

        #
        self.last_steer = 0
        self.last_throttle = 0
        self.last_ego_orientation = 0
        self.last_action = "[0, 1]"
        self.first_time = True
        self.first_1 = True
        self.first_2 = True
        self.last_action_res = [0, 0]
        # qwen2.5
        self.lora_rank = 128
        self.lora_alpha = 256
        self.lora_dropout = 0.05

        # target_modules=['qkv', 'down_proj', 'mlp.0', 'v_proj', 'attn.proj', 'o_proj', 'q_proj', 'up_proj', 'fc2', 'fc1', 'mlp.2', 'gate_proj', 'k_proj', 'lm_head'],
        if self.model_name == "llava":
            self.target_modules = ['down_proj', 'o_proj', 'q_proj', 'up_proj', 'k_proj', 'gate_proj']
        elif self.qwen_backbone == "2b":
            self.target_modules = ['down_proj', 'o_proj', 'q_proj', 'up_proj', 'k_proj', 'gate_proj']
        else:
            self.target_modules = ['down_proj', 'o_proj', 'q_proj', 'up_proj', 'k_proj', 'gate_proj'] # qwen2.5
        self.fine_agent = Supervised_Fine_Tuning(model=self.model, lora_rank=self.lora_rank, lora_alpha=self.lora_alpha,
                                                 lora_dropout=self.lora_dropout, target_modules=self.target_modules,
                                                 data_len=data_len,
                                                 device=device, buffer_dir=buffer_dir, seed=seed,
                                                 project_name=project_name, model_name=model_name,
                                                 use_vla_head=self.use_vla_head, action_dim=self.action_dim,
                                                 save_target_vlm_weights=save_target_vlm_weights,
                                                 save_target_lora_weights=save_target_lora_weights,
                                                 overwrite_target_vlm_weights=overwrite_target_vlm_weights)
        # 
        if self.model_name == "llava": 
            vision_hidden_size = self.model.config.vision_config.hidden_size
            language_hidden_size = self.model.config.text_config.hidden_size
        else:
            vision_hidden_size = self.model.visual.config.hidden_size  # e.g. 1280
            language_hidden_size = self.model.config.hidden_size  # e.g. 3584
        print("vision_hidden_size:", vision_hidden_size)
        print("language_hidden_size:", language_hidden_size)

        # Project visual features into language space for task-guided attention
        self.vis_proj = nn.Linear(vision_hidden_size, language_hidden_size, bias=False)
        self.vis_proj = self.vis_proj.to(device)
        # Learnable temperature initialized to 0.1, preferably constrained to [0.05, 1.0]
        self.temperature = nn.Parameter(torch.tensor(0.1))
        self.temperature.data = self.temperature.data.to(device)

        if self.ft and weight_path and not self.force_text_generation:
            self._load_vla_artifacts(weight_path)

    def _get_hidden_size(self):
        text_config = getattr(getattr(self.model, "config", None), "text_config", None)
        hidden_size = getattr(text_config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(getattr(self.model, "config", None), "hidden_size", None)
        return hidden_size

    def set_cost_profiler(self, profiler):
        self.cost_profiler = profiler
        self.fine_agent.cost_profiler = profiler

    def _profile_start(self):
        if self.cost_profiler is not None:
            return self.cost_profiler.timer_start()
        return time.perf_counter()

    def _profile_duration(self, event, started_at, items=1, details=None, emit_event=False):
        if self.cost_profiler is not None:
            duration_s = self.cost_profiler.timer_elapsed(started_at)
            self.cost_profiler.record_duration(
                event, duration_s, items=items,
                details=details, emit_event=emit_event
            )
            return duration_s
        return time.perf_counter() - started_at

    def _get_action_head_path(self, base_dir):
        candidates = [
            os.path.join(base_dir, "action_head.pt"),
            os.path.join(base_dir, "model", "action_head.pt"),
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return None

    def _load_vla_meta(self, base_dir):
        meta_candidates = [
            os.path.join(base_dir, "vla_meta.json"),
            os.path.join(base_dir, "model", "vla_meta.json"),
        ]
        for meta_path in meta_candidates:
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    return json.load(f)
        return {}

    def _load_vla_artifacts(self, weight_path, merge_adapter=True):
        self.vla_meta = self._load_vla_meta(weight_path)
        self.action_dim = int(self.vla_meta.get("action_dim", self.action_dim))
        self.action_head_hidden_dim = int(self.vla_meta.get("action_head_hidden_dim", self.action_head_hidden_dim))

        action_head_path = self._get_action_head_path(weight_path)
        if action_head_path is not None:
            hidden_size = self._get_hidden_size()
            if hidden_size is not None:
                self.action_head = VLAActionHead(
                    hidden_dim=hidden_size,
                    action_dim=self.action_dim,
                    head_hidden_dim=self.action_head_hidden_dim,
                ).to(self.device)
                self.action_head.load_state_dict(torch.load(action_head_path, map_location=self.device))
                self.action_head.eval()
                print(f"Loaded VLA action head from {action_head_path}")

        checkpoint_dirs = glob.glob(os.path.join(weight_path, "checkpoint-[0-9]*"))
        if merge_adapter and checkpoint_dirs:
            latest_checkpoint = sorted(
                checkpoint_dirs,
                key=lambda p: int(os.path.basename(p).split("-")[-1]) if os.path.basename(p).split("-")[-1].isdigit() else -1
            )[-1]
            print(f"Loading LoRA checkpoint for VLA inference: {latest_checkpoint}")
            peft_model = PeftModel.from_pretrained(self.model, model_id=latest_checkpoint)
            self.model = peft_model.merge_and_unload()
            return

        if merge_adapter and os.path.exists(os.path.join(weight_path, "config.json")):
            try:
                self.model = self.model.__class__.from_pretrained(
                    weight_path,
                    torch_dtype=torch.bfloat16,
                    device_map=self.device,
                    trust_remote_code=True,
                )
                print(f"Loaded merged VLA model from {weight_path}")
            except Exception as exc:
                print(f"Failed to load merged model from {weight_path}: {exc}")

    def _format_action_text(self, action):
        if len(action) < 2:
            action = [0.0, 0.0]
        return f"action:[{action[0]:.2f}, {action[1]:.2f}]"

    def _parse_action_text(self, text):
        if text is None:
            return None
        content = str(text)
        patterns = (
            r"\baction\s*:\s*\[([^\]]+)\]",
            r"\[([^\]]+)\]",
            r"\baction\s*:\s*([^\r\n]+)",
        )
        number_pattern = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
        for pattern in patterns:
            for match in re.finditer(pattern, content, flags=re.IGNORECASE):
                numbers = re.findall(number_pattern, match.group(1))
                if len(numbers) != 2:
                    continue
                parsed = [float(value) for value in numbers]
                if np.all(np.isfinite(parsed)):
                    return parsed
        return None

    def _predict_vla_action(self, inputs):
        if self.action_head is None:
            return None
        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True,
            )
            hidden = outputs.hidden_states[-1]
            attn = inputs["attention_mask"].long()
            pooled_index = attn.sum(dim=1).clamp_min(1) - 1
            pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), pooled_index]
            action = self.action_head(pooled)
            return action.detach().cpu().numpy()

    def get_prompt(self, vlm_obs, scenario, ego_state=None):
        rgb_array = vlm_obs
        rgb_array = rgb_array.astype(np.uint8)  # Cast to uint8

        system, statement = self.get_task_description(scenario)
        if self.prompt_with_ego_state and ego_state is not None:
            speed, yaw = ego_state
            ego_sentence = (
                "In addition to the image, ego's current speed is {:.2f} m/s, "
                "and its heading (yaw) is {:.2f} degrees."
            ).format(float(speed), float(yaw))
            marker = "Output ONLY in this exact format"
            if marker in statement:
                statement = statement.replace(marker, ego_sentence + " " + marker)
            else:
                statement = statement + " " + ego_sentence

        return rgb_array, system, statement

    @staticmethod
    def _build_messages(image, system, statement):
        return [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": statement},
                ],
            },
        ]

    def save_fine_tuning_data(self, vlm_obs, scenario, RL_action, reward, seed, ego_state=None):
        rgb_array, system, statement = self.get_prompt(vlm_obs, scenario, ego_state=ego_state)
        # print("RL_action:", RL_action)
        # print("reward:", reward)
        self.fine_agent.save_fine_tuning_data(
            rgb_array, statement, RL_action, reward, seed, system=system
        )

    def create_json(self):
        self.fine_agent.create_json()

    def reset_data(self):
        self.fine_agent.reset_data()

    def set_training_stage(self, stage):
        self.fine_agent.set_training_stage(stage)

    def _source_vlm_model_path(self):
        """Find the saved source VLM in this run or its resumed source run."""
        initial_path = os.path.abspath(self.initial_weight_path) if self.initial_weight_path else ""
        candidates = []
        if initial_path:
            if os.path.basename(initial_path) == "model_source":
                candidates.append(initial_path)
            candidates.extend((
                os.path.join(os.path.dirname(initial_path), "model_source"),
                os.path.join(initial_path, "model_source"),
                os.path.join(initial_path, "buffer", "model_source"),
            ))
        candidates.append(os.path.join(self.buffer_dir, "model_source"))
        for candidate in candidates:
            if os.path.isfile(os.path.join(candidate, "config.json")):
                return candidate
        raise FileNotFoundError(
            "Source-reset VLM fine-tuning requires a saved source VLM at "
            "<source run>/buffer/model_source or <current run>/buffer/model_source"
        )

    def _reset_target_vlm_to_source(self):
        source_path = self._source_vlm_model_path()
        model_class = type(self.model)
        # Release both references before loading another multi-billion-parameter VLM.
        self.fine_agent.model = None
        self.model = None
        gc.collect()
        torch.cuda.empty_cache()
        self.model = model_class.from_pretrained(
            source_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
            trust_remote_code=True,
        )
        self.fine_agent.model = self.model
        print(f"Reset target VLM fine-tuning base to source checkpoint: {source_path}")

    # Run this function only once
    def train_model(self):
        started_at = self._profile_start()
        training_samples = len(self.fine_agent.train_data)
        if self.reset_target_vlm_to_source_each_round and self.fine_agent.training_stage == "target":
            self._reset_target_vlm_to_source()
        trained_model = self.fine_agent.train_model(self.model, self.processor, self.tokenizer, self.model_id)
        if trained_model is not None:
            self.model = trained_model
            self.fine_agent.model = trained_model
        if self.fine_agent.saved_finetuned_weights_last_train:
            self.has_fine_tuning = self.fine_agent.has_fine_tuning
            if not self.force_text_generation:
                # The SFT layer already merged this round's adapter.  Reload
                # only the separately trained VLA action head.
                self._load_vla_artifacts(
                    self.fine_agent.get_lora_output_dir(), merge_adapter=False
                )
            self.one_time = False
        self._profile_duration(
            "vlm_finetune", started_at,
            items=training_samples,
            details={
                "training_stage": self.fine_agent.training_stage,
                "ft_count": self.get_ft_count(),
                "training_samples": training_samples,
            },
            emit_event=True,
        )

    # Ensure train_model runs only once
    def need_train(self):
        return self.fine_agent.need_train()

    def get_ft_count(self):
        return self.fine_agent.count

    def reset_ft_count(self):
        self.fine_agent.count = 0

    def set_ft_count(self, count):
        self.fine_agent.count = int(count)

    def select_action(self, obs, time_step=0, seed=0, scenario="", ego_state=None):
        inference_started_at = self._profile_start()
        rgb_array, system, statement = self.get_prompt(obs, scenario, ego_state=ego_state)
        output_text, visual_feature, task_feature, action_res = self.predict_after_fine_tuning(
            rgb_array, system, statement
        )
        self.first_1 = True
        self.first_2 = True

        parse_started_at = self._profile_start()
        if action_res is None:
            action_res = self._parse_action_text(output_text)
        parsed_successfully = action_res is not None
        action_parse_s = self._profile_duration("vlm_action_parse", parse_started_at)
        if self.cost_profiler is not None:
            self.cost_profiler.increment("vlm_action_parse_attempts")
            self.cost_profiler.increment(
                "vlm_action_parse_successes" if parsed_successfully else "vlm_action_parse_failures"
            )
        if action_res is None:
            action_res = self.last_action_res

        self.last_action = self._format_action_text(action_res)
        try:
            steer_res = float(action_res[0])
            throttle_res = float(action_res[1])
        except Exception:
            steer_res = 0.0
            throttle_res = 0.5
            action_res = [steer_res, throttle_res]

        steer_res = max(-1.0, min(1.0, steer_res))
        throttle_res = max(-1.0, min(1.0, throttle_res))
        total_s = self._profile_duration("vlm_inference_total", inference_started_at)
        if self.cost_profiler is not None:
            timings = getattr(self, "_last_vlm_timings", {})
            self.cost_profiler.record_vlm_inference(
                total_s=total_s,
                step=time_step,
                task=scenario,
                input_preparation_s=timings.get("input_preparation_s", 0.0),
                forward_generation_s=timings.get("forward_generation_s", 0.0),
                embedding_extraction_s=timings.get("embedding_extraction_s", 0.0),
                action_parse_s=action_parse_s,
                action_mode=self.action_mode,
                parsed_successfully=parsed_successfully,
            )

        vlm_log_filepath = os.path.join(self.res_dir, "vlm_log.txt")
        eval_log_txt_formatter = (
            "[step]:{step},\n[statement]:{statement},\n[throttle]:{throttle},\n"
            "[steer]:{steer},\n[len_res]:{len_res},\n[reason]:{reason}\n----------------\n "
        )
        to_write = eval_log_txt_formatter.format(step=time_step,
                                                 statement=statement,
                                                 throttle=throttle_res,
                                                 steer=steer_res,
                                                 len_res=0,
                                                 reason=output_text)

        log_started_at = time.perf_counter()
        with open(vlm_log_filepath, "a") as f:
            f.write(to_write)
        if self.cost_profiler is not None:
            self.cost_profiler.record_duration(
                "vlm_text_log_io", time.perf_counter() - log_started_at, emit_event=False
            )

        if type(action_res) is float or len(action_res) != 2:
            print("len error action_res", action_res)
            action_res = self.last_action_res

        self.last_action_res = action_res

        return [steer_res, throttle_res], visual_feature, task_feature

    def predict_after_fine_tuning(self, rgb_array, system, statement):
        input_started_at = self._profile_start()
        image = Image.fromarray(rgb_array, 'RGB')
        messages = self._build_messages(image, system, statement)

        if self.model_name == "Qwen":
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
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
            sys.exit()

        inputs = inputs.to(self.device)
        input_preparation_s = self._profile_duration("vlm_input_preparation", input_started_at)

        if self.has_fine_tuning and self.one_time:
            base_dir = self.fine_agent.get_lora_output_dir()
            latest_lora_weight_path = self.fine_agent.get_latest_lora_checkpoint()
            if latest_lora_weight_path is not None:
                self._load_vla_artifacts(base_dir)
            self.one_time = False

        self.model = self.model.eval()
        forward_started_at = self._profile_start()
        action_res = None
        if (not self.force_text_generation) and self.action_head is not None:
            action_pred = self._predict_vla_action(inputs)
            if action_pred is not None:
                action_res = [round(float(value), 2) for value in action_pred[0]]
                output_text = self._format_action_text(action_res)
            else:
                output_text = ""
        else:
            if self.model_name == "Qwen":
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.8,
                )
                generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                output_text = self.processor.batch_decode(
                    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0]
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
                sys.exit()

        forward_generation_s = self._profile_duration("vlm_forward_generation", forward_started_at)
        feature_started_at = self._profile_start()
        visual_feature, task_feature = self.get_visual_task_feat(inputs)
        embedding_extraction_s = self._profile_duration("online_embedding_extraction", feature_started_at)
        self._last_vlm_timings = {
            "input_preparation_s": input_preparation_s,
            "forward_generation_s": forward_generation_s,
            "embedding_extraction_s": embedding_extraction_s,
        }
        return output_text, visual_feature, task_feature, action_res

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
            if self.model_name == "Qwen":
                raw_visual_features = self.model.visual(
                    inputs["pixel_values"],
                    grid_thw=inputs["image_grid_thw"],
                ).float()
            else:
                model_core = getattr(self.model, "model", self.model)
                vision_tower = getattr(model_core, "vision_tower", None)
                if vision_tower is None:
                    raise AttributeError("Llava vision tower is unavailable in the loaded model")
                vision_outputs = vision_tower(inputs["pixel_values"], output_hidden_states=True)
                feature_layer = getattr(self.model.config, "vision_feature_layer", -2)
                raw_visual_features = vision_outputs.hidden_states[feature_layer]
                if getattr(self.model.config, "vision_feature_select_strategy", "default") == "default":
                    raw_visual_features = raw_visual_features[:, 1:]
                raw_visual_features = raw_visual_features.squeeze(0).float()

            # B. Extract language features
            if self.model_name == "Qwen":
                outputs = self.model.language_model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    output_hidden_states=True,
                )
            else:
                outputs = self.model(
                    **inputs,
                    output_hidden_states=True,
                    return_dict=True,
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
            # print("raw_visual_features:", raw_visual_features.shape)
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

            if self.visual_pool_mode == "avg":
                visual_feature = avg_norm
            elif self.visual_pool_mode == "max":
                visual_feature = max_norm
            else:
                visual_feature = torch.cat([avg_norm, max_norm], dim=-1)

            # Normalize the full vector downstream
            visual_feature = F.normalize(visual_feature, p=2, dim=-1)
            task_feature = F.normalize(task_feature, p=2, dim=-1)  # [D_lang]

        return visual_feature, task_feature

    def get_task_description(self, scenario):
        system = ("You are an AI assistant in an autonomous driving system in Carla. Analyze the front RGB "
        "camera image and output throttle and steering values. Throttle ? [?1, 1]: ?0 means "
        "deceleration, >0 means acceleration. Steer ? [?1, 1]: <0 for left, >0 for right, "
        "and 0 for straight. ")
        if scenario == "ghost_static":
            scene = "The ego vehicle is driving along an urban road with roadside structures. "
        elif scenario == "highway":
            scene = "The ego vehicle is driving on a straight highway with surrounding traffic. "
        elif scenario == "shelter_car":
            scene = "The ego vehicle is driving along a town road with intersections and surrounding traffic. "
        else:
            print("Error: scenario not found")
            sys.exit()

        statement = scene + (
            "Drive safely based on the current image. Stay in the lane when safe, "
            "and adjust steering and speed to avoid visible obstacles, including "
            "vehicles and pedestrians. Slow down or brake when necessary. "
            "Output ONLY in this exact format:action:[steer, throttle]"
        )

        return system, statement

    def update_cached_features(self, cached_images, task=""):
        """
        Recompute visual features for all cached images in batches using the fine-tuned VLM.
        :param cached_images: list of rgb_array (list of np arrays, shape [H, W, 3])
        :return: list of cls_tokens (each [2048])
        """
        # 1. Prepare batched inputs
        image = Image.fromarray(cached_images, 'RGB')
        image = image.resize((280, 280))
        system, statement = self.get_task_description(task)

        # 2. Use the same processor as predict_after_fine_tuning for batch inputs
        if self.model_name == "Qwen":
            # Process image batches with the Qwen processor
            messages = self._build_messages(image, system, statement)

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
            messages = self._build_messages(image, system, statement)
            text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self.processor(images=image, text=text, return_tensors='pt')
        else:
            raise ValueError(f"Unsupported model: {self.model_name}")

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

        feature_started_at = self._profile_start()
        visual_feature, task_feature = self.get_visual_task_feat(inputs)
        self._profile_duration("memory_embedding_reencoding", feature_started_at)

        return visual_feature, task_feature
