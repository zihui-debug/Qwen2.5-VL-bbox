import transformers
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="Qwen/Qwen2.5-VL-3B-Instruct")
    tune_mm_llm: bool = field(default=False)
    tune_mm_mlp: bool = field(default=False)
    tune_mm_vision: bool = field(default=False)
    freeze_trainable_layers: int = field(
        default=0,
        metadata={
            "help": "Number of LLM layers to keep trainable during freeze fine-tuning. "
                    "Positive: last N layers trainable. Negative: first N layers trainable. "
                    "0: disabled (all layers follow tune_mm_llm setting)."
        },
    )
    freeze_trainable_modules: str = field(
        default="all",
        metadata={
            "help": "Comma-separated list of sub-module names to unfreeze within trainable layers "
                    "(e.g., 'self_attn,input_layernorm,post_attention_layernorm'). "
                    "'all' means all sub-modules in trainable layers are unfrozen."
        },
    )
    freeze_extra_modules: Optional[str] = field(
        default=None,
        metadata={
            "help": "Comma-separated list of extra non-layer modules to keep trainable "
                    "(e.g., 'norm,embed_tokens,lm_head'). These are top-level model attributes."
        },
    )

@dataclass
class DataArguments:
    use_bbox_loss: bool = field(default=False, metadata={"help": "Whether to use additional bbox loss."})
    bbox_loss_weight: float = field(default=1.0, metadata={"help": "Weight multiplier for bbox loss. Use small values (e.g. 0.01) to balance with CE loss."})
    bbox_normalize_coords: bool = field(default=False, metadata={"help": "Normalize bbox coordinates to [0,1] before computing loss, reducing loss scale from ~1000 to ~1."})
    dataset_use: str = field(default="")
    video_max_frames: Optional[int] = field(default=8)
    video_min_frames: Optional[int] = field(default=4)
    data_flatten: bool = field(default=False)
    data_packing: bool = field(default=False)
    base_interval: int = field(default=2)
    max_pixels: int = field(default=28 * 28 * 576)
    min_pixels: int = field(default=28 * 28 * 16)
    video_max_frame_pixels: int = field(default=32 * 28 * 28)
    video_min_frame_pixels: int = field(default=4 * 28 * 28)
    video_fps: float = field(default=2.0, metadata={"help": "Video FPS for Qwen3-VL temporal encoding fallback"})


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=512,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    mm_projector_lr: Optional[float] = None
    vision_tower_lr: Optional[float] = None
