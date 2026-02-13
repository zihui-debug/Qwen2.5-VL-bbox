# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Qwen2.5-VL is a vision-language model framework from Alibaba's Qwen team. This repository contains:
- **qwen-vl-finetune/**: Training framework for fine-tuning Qwen2-VL and Qwen2.5-VL models
- **qwen-vl-utils/**: Utility library for vision processing (published as `qwen-vl-utils` package)
- **cookbooks/**: Jupyter notebooks demonstrating model capabilities
- **web_demo_mm.py** & **web_demo_streaming/**: Gradio-based web interfaces

## Common Commands

### Training (Fine-tuning)
```bash
# Single-node training (auto-detects GPUs)
cd qwen-vl-finetune
torchrun --nproc_per_node=$(nvidia-smi --list-gpus | wc -l) \
         --master_addr=127.0.0.1 \
         --master_port=29500 \
         qwenvl/train/train_qwen.py \
         --model_name_or_path Qwen/Qwen2.5-VL-7B-Instruct \
         --dataset_use your_dataset \
         --deepspeed ./scripts/zero3.json \
         --output_dir ./checkpoints

# Use existing scripts
bash scripts/sft_7b.sh      # 7B model
bash scripts/sft_32b.sh     # 32B model (requires 8x 80GB GPUs)
```

### Data Validation & Preparation
```bash
# Validate dataset images/videos exist
python tools/check_image.py <json_file> <media_folder>

# Pack data into even-length buckets (for data_packing mode)
python tools/pack_data.py <input_json> <output_json>
```

### Web Demo
```bash
# Standard demo
python web_demo_mm.py [--flash-attn2]

# Streaming video chat
cd web_demo_streaming && python app.py [--flash-attn2]
```

### vLLM Deployment
```bash
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000 --host 0.0.0.0 \
     --dtype bfloat16 --limit-mm-per-prompt image=5,video=5
```

## Architecture

### Training Framework (`qwen-vl-finetune/qwenvl/`)

```
qwenvl/
├── train/
│   ├── train_qwen.py   # Main entry point - calls HF Trainer
│   ├── trainer.py      # Custom Trainer with FlashAttention-2 support
│   └── argument.py     # ModelArguments, DataArguments, TrainingArguments dataclasses
└── data/
    ├── __init__.py     # Dataset registry (data_dict) - add datasets here
    ├── data_qwen.py    # Core data loading and preprocessing
    ├── data_qwen_packed.py  # Packed/batched data format support
    └── rope2d.py       # 2D RoPE implementation for vision tokens
```

### Key Training Arguments

| Argument | Purpose |
|----------|---------|
| `--tune_mm_vision` | Train vision encoder (set False for mixed image+video) |
| `--tune_mm_mlp` | Train projector/MLP layers |
| `--tune_mm_llm` | Train language model |
| `--data_flatten` | Concatenate batch sequences |
| `--data_packing` | Use packed data format (requires preprocessing) |
| `--max_pixels` / `--min_pixels` | Image resolution bounds (e.g., 576*28*28) |
| `--video_max_frames` / `--video_min_frames` | Video frame limits |

### Dataset Configuration

Datasets are registered in `qwen-vl-finetune/qwenvl/data/__init__.py`:
```python
MY_DATASET = {
    "annotation_path": "/path/to/annotations.json",
    "data_path": "/path/to/media/",  # Can be empty if paths are absolute
}
data_dict = {"my_dataset": MY_DATASET, ...}
```

Use with sampling rate: `--dataset_use "my_dataset%50"` (samples 50%)

### Data Format

JSON with `image`/`video` + `conversations` fields:
```json
{
    "image": "path/to/image.jpg",
    "conversations": [
        {"from": "human", "value": "<image>\nDescribe this image."},
        {"from": "gpt", "value": "Response text"}
    ]
}
```
- Use `<image>` and `<video>` tokens in human messages
- Each token must correspond to exactly one media file

## Dependencies

Key versions from the training framework:
- torch==2.6.0, torchvision==0.21.0
- transformers==4.50.0+ (build from source for latest Qwen2.5-VL support)
- deepspeed==0.16.4
- flash_attn==2.7.4+ (recommended for efficiency)
- qwen-vl-utils[decord] (for video processing)
