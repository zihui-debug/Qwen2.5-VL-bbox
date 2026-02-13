#!/bin/bash

# Parse command line arguments
# Usage: bash script.sh [nnodes] [node_rank] [master_addr] [master_port] [nproc_per_node]
# Example: bash script.sh 2 0 10.96.11.2 29500 8

# Distributed training configuration
NNODES=${1:-${NNODES:-1}}
NODE_RANK=${2:-${NODE_RANK:-0}}
MASTER_ADDR=${3:-${MASTER_ADDR:-"127.0.0.1"}}
MASTER_PORT=${4:-${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}}
NPROC_PER_NODE=${5:-${NPROC_PER_NODE:-8}}

# DeepSpeed configuration
deepspeed=./scripts/zero3.json

# Model configuration
# llm=/softhome/zhengshurong/data/hf_cache/Qwen/Qwen2.5-VL-7B-Instruct
llm=/softhome/zhengshurong/data/project/Qwen2.5-VL/qwen-vl-finetune/checkpoints/Qwen2.5-VL-7B-Instruct-video_r1_video_image165k-longvideoreason51k-rewatch47k-textcot-sft-lr5e-5-bs32  # Using HuggingFace model ID

# Training hyperparameters
lr=5e-5
batch_size=1
grad_accum_steps=4

# Training entry point
entry_file=qwenvl/train/train_qwen.py

# Dataset configuration (replace with public dataset names)
datasets=conan_cot_imageformat

# Output configuration
run_name="Qwen2.5-VL-7B-Instruct-video_r1_video_image165k-longvideoreason51k-rewatch47k-textcot-sft-lr5e-5-bs32-conan60k_imageformat-sft-lr5e-5-bs32"
output_dir=./checkpoints/video/Qwen2.5-VL-7B-Instruct-video_r1_video_image165k-longvideoreason51k-rewatch47k-textcot-sft-lr5e-5-bs32-conan60k_imageformat-sft-lr5e-5-bs32

# Log configuration
mkdir -p ${output_dir}/logs
timestamp=$(date +"%Y%m%d_%H%M%S")
log_file="${output_dir}/logs/train_node${NODE_RANK}_${timestamp}.log"

# Training arguments
args="
    --deepspeed ${deepspeed} \
    --model_name_or_path "${llm}" \
    --dataset_use ${datasets} \
    --data_flatten True \
    --tune_mm_vision False \
    --tune_mm_mlp True \
    --tune_mm_llm True \
    --bf16 \
    --output_dir ${output_dir} \
    --num_train_epochs 1 \
    --per_device_train_batch_size ${batch_size} \
    --per_device_eval_batch_size $((batch_size*2)) \
    --gradient_accumulation_steps ${grad_accum_steps} \
    --max_pixels 451584 \
    --min_pixels 12544 \
    --eval_strategy "no" \
    --save_strategy "steps" \
    --save_steps 1000 \
    --save_total_limit 1 \
    --learning_rate ${lr} \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --model_max_length 16384 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --run_name ${run_name} \
    --report_to wandb"

# Print training configuration
echo "=========================================="
echo "Training Configuration"
echo "=========================================="
echo "MASTER_ADDR: ${MASTER_ADDR}"
echo "MASTER_PORT: ${MASTER_PORT}"
echo "NNODES: ${NNODES}"
echo "NODE_RANK: ${NODE_RANK}"
echo "NPROC_PER_NODE: ${NPROC_PER_NODE}"
echo "WORLD_SIZE: $((NNODES * NPROC_PER_NODE))"
echo "OUTPUT_DIR: ${output_dir}"
echo "LOG_FILE: ${log_file}"
echo "=========================================="

# Launch training
torchrun --nproc_per_node=${NPROC_PER_NODE} \
         --nnodes=${NNODES} \
         --node_rank=${NODE_RANK} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         ${entry_file} ${args} 2>&1 | tee ${log_file}

# deepspeed --hostfile=hostfile \
#     ${entry_file} \
#     ${args} \
#     --logging_steps 1