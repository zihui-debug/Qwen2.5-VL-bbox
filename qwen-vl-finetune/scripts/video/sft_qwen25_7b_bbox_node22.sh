#!/bin/bash

# Parse command line arguments
# Usage: bash script.sh [nnodes] [node_rank] [master_addr] [master_port] [nproc_per_node]
# Single node debug: bash script.sh 1 0 node23 29500 1
# Multi-node example:
#   node22: bash script.sh 2 0 node23 29500 8
#   node23: bash script.sh 2 1 node23 29500 8

NNODES=${1:-1}
NODE_RANK=${2:-0}
MASTER_ADDR=${3:-"node23"}
MASTER_PORT=${4:-$(shuf -i 20001-29999 -n 1)}
NPROC_PER_NODE=${5:-8} # Default to 8 for multi-node training

# DeepSpeed configuration
deepspeed=./scripts/zero3.json

# Model configuration
llm=/mnt/data/home/zhengshurong/model/Qwen2.5-VL-7B-Instruct

# Training hyperparameters
lr=1e-5
batch_size=1
grad_accum_steps=8

# Training entry point
entry_file=qwenvl/train/train_qwen.py

# Dataset configuration
datasets=self_holmes_multiturn

# Output configuration
run_name="Qwen2.5-VL-7B-Instruct-self_holmes_multiturn-bbox-sft-lr1e-5-bs128"
output_dir=./checkpoints/video/${run_name}

# Log configuration
mkdir -p ${output_dir}/logs
timestamp=$(date +"%Y%m%d_%H%M%S")
log_file="${output_dir}/logs/train_node${NODE_RANK}_${timestamp}.log"

# Training arguments
# Always use deepspeed (remove skip for single GPU since ipdb debug phase is done)
deepspeed_arg="--deepspeed ${deepspeed}"

args="
    ${deepspeed_arg} \
    --model_name_or_path "${llm}" \
    --dataset_use ${datasets} \
    --data_flatten True \
    --tune_mm_vision True \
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
    --save_total_limit 10 \
    --learning_rate ${lr} \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --model_max_length 25000 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --run_name ${run_name} \
    --report_to wandb \
    --use_bbox_loss True \
    --bbox_loss_weight 0.01 \
    --bbox_normalize_coords False"

# Print training configuration
echo "=========================================="
echo "Training Configuration (BBox Task)"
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

# NCCL configuration
export NCCL_DEBUG=INFO

if [ "$NNODES" -eq 1 ]; then
    # Single node: disable network, use local GPU communication only
    export NCCL_IB_DISABLE=1
    export NCCL_P2P_LEVEL=NVL
else
    # Multi-node: configure network interfaces
    export NCCL_SOCKET_IFNAME=^lo,docker,virbr,veth,br-,flannel,cni,enp
    export NCCL_NET_GDR_LEVEL=0
    export NCCL_IGNORE_DISABLED_P2P=1
fi

export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0
export NCCL_NVLS_ENABLE=0

# WandB configuration
export WANDB_API_KEY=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
export WANDB_PROJECT=thinkwithvideo
# Ensure correct python env
export PATH=/mnt/data/home/zhengshurong/miniconda3/envs/thinkwithvideo/bin:$PATH

# Launch training
torchrun --nproc_per_node=${NPROC_PER_NODE} \
         --nnodes=${NNODES} \
         --node_rank=${NODE_RANK} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         ${entry_file} ${args} 2>&1 | tee ${log_file}

