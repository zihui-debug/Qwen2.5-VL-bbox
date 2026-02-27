# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import logging
import pathlib
import torch
import transformers
import json
from typing import Dict
import shutil
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

import qwenvl.train.trainer
from trainer import replace_qwen2_vl_attention_class

from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
)
from qwenvl.train.modeling_qwen2_5_vl_bbox import Qwen2_5_VLForBBoxGeneration
try:
    from transformers import Qwen3VLForConditionalGeneration
    HAS_QWEN3VL = True
except ImportError:
    HAS_QWEN3VL = False

try:
    from transformers import Qwen3VLMoeForConditionalGeneration
    HAS_QWEN3VL_MOE = True
except ImportError:
    HAS_QWEN3VL_MOE = False

from qwenvl.data.data_qwen import make_supervised_data_module
from qwenvl.data.data_qwen_packed import make_supervised_data_module_packed
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
from transformers import AutoTokenizer, AutoProcessor, Qwen2VLImageProcessor, Trainer

try:
    import wandb
    if "wandb" in os.environ.get("WANDB_DISABLED", ""):
        pass
    else:
        wandb.init(mode='offline')
except ImportError:
    pass

local_rank = None

# Fix for PyTorch 2.6+ and DeepSpeed compatibility
import torch
try:
    from deepspeed.runtime.zero.config import ZeroStageEnum
    torch.serialization.add_safe_globals([ZeroStageEnum])
except Exception as e:
    print(f"Warning: Could not add DeepSpeed safe globals: {e}")


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def _get_llm(model):
    """Return the LLM sub-module (has .layers, .embed_tokens, .norm).

    Qwen2/2.5-VL: model.model IS the LLM (Qwen2VLModel / Qwen2_5_VLModel).
    Qwen3-VL:     model.model is Qwen3VLModel; actual LLM lives under .language_model.
    """
    if hasattr(model.model, "language_model"):
        return model.model.language_model
    return model.model


def _print_trainable_parameters(module, label: str = "") -> None:
    """Print trainable vs total parameter counts for any nn.Module.

    Uses PEFT's print_trainable_parameters() when available (LoRA models),
    otherwise falls back to a manual count compatible with DeepSpeed ZeRO.
    """
    if hasattr(module, "print_trainable_parameters"):
        module.print_trainable_parameters()
        return

    def _numel(p):
        return getattr(p, "ds_numel", None) or p.numel()

    trainable = sum(_numel(p) for p in module.parameters() if p.requires_grad)
    total = sum(_numel(p) for p in module.parameters())
    pct = 100.0 * trainable / total if total > 0 else 0.0
    prefix = f"{label}: " if label else ""
    print(f"{prefix}trainable params: {trainable:,} || all params: {total:,} || trainable%: {pct:.4f}")


def print_param_names(model) -> None:
    """Print trainable parameter names (full list) and frozen parameter
    summary (grouped by module prefix) for easy verification.

    Only runs on rank 0.
    """
    if local_rank != 0:
        return

    def _numel(p):
        return getattr(p, "ds_numel", None) or p.numel()

    trainable, frozen = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable.append((name, _numel(param)))
        else:
            frozen.append((name, _numel(param)))

    sep = "=" * 70

    # ── Trainable parameters (full list) ──────────────────────
    print(f"\n{sep}")
    total_trainable = sum(n for _, n in trainable)
    print(f"TRAINABLE PARAMETERS  ({len(trainable)} tensors, {total_trainable:,} params)")
    print(sep)
    for name, numel in trainable:
        print(f"  [TRAIN]  {name:<70s}  {numel:>12,}")

    # ── Frozen parameters (grouped by 2-level prefix) ─────────
    print(f"\n{sep}")
    total_frozen = sum(n for _, n in frozen)
    print(f"FROZEN PARAMETERS  ({len(frozen)} tensors, {total_frozen:,} params)")
    print(sep)
    from collections import defaultdict
    groups: dict = defaultdict(lambda: [0, 0])   # prefix → [tensor_count, param_count]
    for name, numel in frozen:
        parts = name.split(".")
        prefix = ".".join(parts[:2]) if len(parts) >= 2 else parts[0]
        groups[prefix][0] += 1
        groups[prefix][1] += numel
    for prefix, (cnt, num) in sorted(groups.items()):
        print(f"  [FROZEN] {prefix:<50s}  {cnt:>5} tensors  {num:>14,} params")

    print(sep)
    total = total_trainable + total_frozen
    pct = 100.0 * total_trainable / total if total > 0 else 0.0
    print(f"TOTAL: {total_trainable:,} / {total:,} trainable  ({pct:.2f}%)")
    print(sep)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def set_model(model_args, model):
    if model_args.tune_mm_vision:
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_mlp:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = True
        # Qwen3-VL has additional deepstack mergers alongside the main merger
        if hasattr(model.visual, "deepstack_merger_list"):
            for n, p in model.visual.deepstack_merger_list.named_parameters():
                p.requires_grad = True
    else:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = False
        if hasattr(model.visual, "deepstack_merger_list"):
            for n, p in model.visual.deepstack_merger_list.named_parameters():
                p.requires_grad = False

    llm = _get_llm(model)

    if model_args.tune_mm_llm:
        for n, p in llm.named_parameters():
            p.requires_grad = True
        for p in model.lm_head.parameters():
            p.requires_grad = True

        # Freeze fine-tuning: selectively freeze LLM layers
        if model_args.freeze_trainable_layers != 0:
            num_layers = len(llm.layers)
            freeze_trainable_layers = model_args.freeze_trainable_layers

            if freeze_trainable_layers > 0:
                # Positive: last N layers trainable
                trainable_layer_ids = list(range(num_layers - freeze_trainable_layers, num_layers))
            else:
                # Negative: first N layers trainable
                trainable_layer_ids = list(range(-freeze_trainable_layers))

            # Clamp to valid range
            trainable_layer_ids = [i for i in trainable_layer_ids if 0 <= i < num_layers]
            frozen_layer_ids = [i for i in range(num_layers) if i not in trainable_layer_ids]

            rank0_print(f"[Freeze] Total LLM layers: {num_layers}")
            rank0_print(f"[Freeze] Trainable layers: {trainable_layer_ids}")
            rank0_print(f"[Freeze] Frozen layers: {frozen_layer_ids}")

            # Step 1: Freeze all LLM parameters
            for p in llm.parameters():
                p.requires_grad = False
            for p in model.lm_head.parameters():
                p.requires_grad = False

            # Step 2: Unfreeze specified sub-modules in trainable layers
            freeze_trainable_modules = model_args.freeze_trainable_modules.strip()
            if freeze_trainable_modules == "all":
                for idx in trainable_layer_ids:
                    for p in llm.layers[idx].parameters():
                        p.requires_grad = True
            else:
                module_names = [m.strip() for m in freeze_trainable_modules.split(",")]
                for idx in trainable_layer_ids:
                    layer = llm.layers[idx]
                    for name in module_names:
                        if hasattr(layer, name):
                            for p in getattr(layer, name).parameters():
                                p.requires_grad = True
                        else:
                            rank0_print(f"[Freeze] Warning: layer {idx} has no sub-module '{name}'")

            # Step 3: Unfreeze extra non-layer modules (e.g. "norm", "lm_head")
            if model_args.freeze_extra_modules:
                extra_modules = [m.strip() for m in model_args.freeze_extra_modules.split(",")]
                for name in extra_modules:
                    if name == "lm_head":
                        for p in model.lm_head.parameters():
                            p.requires_grad = True
                        rank0_print(f"[Freeze] Unfreezing extra module: lm_head")
                    elif hasattr(llm, name):
                        for p in getattr(llm, name).parameters():
                            p.requires_grad = True
                        rank0_print(f"[Freeze] Unfreezing extra module: llm.{name}")
                    else:
                        rank0_print(f"[Freeze] Warning: no module '{name}' found in LLM")
    else:
        for n, p in llm.named_parameters():
            p.requires_grad = False
        for p in model.lm_head.parameters():
            p.requires_grad = False


def train(attn_implementation="flash_attention_2"):
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    model_path_lower = model_args.model_name_or_path.lower()
    if "qwen3" in model_path_lower:
        if not HAS_QWEN3VL:
            raise ImportError(
                "Qwen3-VL requires transformers >= 4.57. "
                "Run: pip install 'transformers>=4.57'"
            )
        model_name = Path(model_args.model_name_or_path.rstrip("/")).name.lower()
        if "-a" in model_name and HAS_QWEN3VL_MOE:
            # MoE variant, e.g. Qwen3-VL-30B-A3B-Instruct
            model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                attn_implementation=attn_implementation,
                torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
            )
        else:
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                attn_implementation=attn_implementation,
                torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
            )
        _proc = AutoProcessor.from_pretrained(model_args.model_name_or_path)
        data_args.image_processor = _proc.image_processor
        data_args.video_processor = getattr(_proc, 'video_processor', _proc.image_processor)
        data_args.model_type = "qwen3vl"
    elif "qwen2.5" in model_path_lower:
        if data_args.use_bbox_loss:
            model_class = Qwen2_5_VLForBBoxGeneration
        else:
            model_class = Qwen2_5_VLForConditionalGeneration
            
        model = model_class.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        _proc = AutoProcessor.from_pretrained(model_args.model_name_or_path)
        data_args.image_processor = _proc.image_processor
        data_args.video_processor = getattr(_proc, 'video_processor', _proc.image_processor)
        data_args.model_type = "qwen2.5vl"
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.image_processor = Qwen2VLImageProcessor.from_pretrained(
            model_args.model_name_or_path,
        )
        data_args.video_processor = data_args.image_processor
        data_args.model_type = "qwen2vl"

    if data_args.data_flatten:
        # The data_flatten varlen-attention patch only works with transformers < 4.52
        # (uses _flash_attention_forward / _update_causal_mask hooks).
        # For newer transformers or Qwen3-VL, fall back to standard (padded) batching.
        try:
            import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as _q25m
            _has_old_api = hasattr(_q25m, "_flash_attention_forward")
        except Exception:
            _has_old_api = False

        if data_args.model_type == "qwen3vl" or not _has_old_api:
            rank0_print(
                "[Warning] data_flatten varlen patch not supported for this model/transformers version; "
                "disabling data_flatten (using padded batching)."
            )
            data_args.data_flatten = False
        else:
            replace_qwen2_vl_attention_class()

    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    if data_args.use_bbox_loss:
        special_tokens_dict = {'additional_special_tokens': ['<|x1|>', '<|y1|>', '<|x2|>', '<|y2|>']}
        num_added_toks = tokenizer.add_special_tokens(special_tokens_dict)
        if num_added_toks > 0:
            model.resize_token_embeddings(len(tokenizer))
            rank0_print(f"Added {num_added_toks} special tokens: {special_tokens_dict['additional_special_tokens']}")

            # Ensure the new embeddings are trainable if the user hasn't specified otherwise
            # But we leave it to set_model logic mostly.
            # Note: if tune_mm_llm is False, embed_tokens is frozen.
            # We might want to warn the user.
            if not model_args.tune_mm_llm and (not model_args.freeze_extra_modules or "embed_tokens" not in model_args.freeze_extra_modules):
                 rank0_print("Warning: use_bbox_loss is True but tune_mm_llm is False and embed_tokens is not in freeze_extra_modules. The new token embeddings will not be trained!")

        # Apply bbox loss configuration
        model.bbox_loss_weight = data_args.bbox_loss_weight
        model.bbox_normalize_coords = data_args.bbox_normalize_coords
        rank0_print(f"BBox loss config: weight={data_args.bbox_loss_weight}, normalize_coords={data_args.bbox_normalize_coords}")

    set_model(model_args, model)

    # Explicitly ensure bbox_head is trainable (set_model doesn't cover it)
    if data_args.use_bbox_loss and hasattr(model, 'bbox_head'):
        for p in model.bbox_head.parameters():
            p.requires_grad = True

    if torch.distributed.get_rank() == 0:
        _print_trainable_parameters(model.visual, "Vision Module")
        _print_trainable_parameters(_get_llm(model), "LLM")
        if data_args.use_bbox_loss and hasattr(model, 'bbox_head'):
            _print_trainable_parameters(model.bbox_head, "BBox Head")
        print_param_names(model)
    
    if data_args.data_packing:
        data_module = make_supervised_data_module_packed(tokenizer=tokenizer, data_args=data_args)
    else:
        data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    trainer = Trainer(
        model=model, processing_class=tokenizer, args=training_args, **data_module
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("checkpoint found, resume training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()
    data_args.image_processor.save_pretrained(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)

    # Copy generation_config.json and chat_template.json from original model
    # These are needed by vLLM and other inference frameworks
    for extra_file in ["generation_config.json", "chat_template.json"]:
        src = os.path.join(model_args.model_name_or_path, extra_file)
        dst = os.path.join(training_args.output_dir, extra_file)
        if os.path.isfile(src) and not os.path.isfile(dst):
            shutil.copy2(src, dst)

    model.config.use_cache = True

    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)


if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")
