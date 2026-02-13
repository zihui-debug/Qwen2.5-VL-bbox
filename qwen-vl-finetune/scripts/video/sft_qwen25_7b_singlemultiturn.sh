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

# Validate multi-node configuration
if [ "$NNODES" -gt 1 ] && [ "$MASTER_ADDR" == "127.0.0.1" ]; then
    echo "ERROR: Multi-node training requires a valid MASTER_ADDR!"
    echo "Usage for multi-node: bash $0 <nnodes> <node_rank> <master_addr> <master_port> <nproc_per_node>"
    echo "Example:"
    echo "  Node 0: bash $0 2 0 10.96.11.2 29500 8"
    echo "  Node 1: bash $0 2 1 10.96.11.2 29500 8"
    exit 1
fi

# DeepSpeed configuration
deepspeed=./scripts/zero3.json

# Model configuration
llm=/softhome/zhengshurong/data/hf_cache/Qwen/Qwen2.5-VL-7B-Instruct  # Using HuggingFace model ID
# llm=/softhome/zhengshurong/data/project/Qwen2.5-VL/qwen-vl-finetune/checkpoints/video/Qwen2.5-VL-7B-Instruct-video_r1_video_image165k-longvideoreason51k-rewatch47k-textcot_userprompt_videofirst_fps-sft-lr1e-5-bs128

# Training hyperparameters
lr=1e-5
batch_size=1
grad_accum_steps=16

# Training entry point
entry_file=qwenvl/train/train_qwen.py

# Dataset configuration (replace with public dataset names)
datasets=video_r1_video_text_cot_userprompt_videofirst,video_r1_image_text_cot_userprompt_imagefirst,longvideo_reason_text_cot_userprompt_videofirst,rewatch_text_cot_userprompt_videofirst,self_holmes_caption,self_longvideoreason_caption,openo3video_stgr_singleturn,self_holmes_multiturn,self_longvideoreason_multiturn

# Output configuration
# run_name="Qwen2.5-VL-7B-Instruct-longvideoreason_multiturn3k-sft-lr5e-5-bs32"
# output_dir=./checkpoints/video/Qwen2.5-VL-7B-Instruct-longvideoreason_multiturn3k-sft-lr5e-5-bs32

# run_name="Qwen2.5-VL-7B-Instruct-holmes_multiturn100-sft-lr5e-5-bs32"
# output_dir=./checkpoints/video/Qwen2.5-VL-7B-Instruct-holmes_multiturn100-sft-lr5e-5-bs32

run_name="Qwen2.5-VL-7B-Instruct-video_r1_video_image165k-longvideoreason51k-rewatch47k-textcot_userprompt_videofirst_fps-self_caption_1k2-openo3video_stgr_7k-self_holmes_multiturn_1k5-self_longvideoreason_multiturn_5k3-sft-lr1e-5-bs128"
output_dir=./checkpoints/video/Qwen2.5-VL-7B-Instruct-video_r1_video_image165k-longvideoreason51k-rewatch47k-textcot_userprompt_videofirst_fps-self_caption_1k2-openo3video_stgr_7k-self_holmes_multiturn_1k5-self_longvideoreason_multiturn_5k3-sft-lr1e-5-bs128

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
    --save_steps 300 \
    --save_total_limit 5 \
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

# NCCL configuration
# The issue is NCCL can't find a valid socket interface because bond interfaces don't work
# Solution: Use NCCL with local communication only, rely on torchrun for coordination

export NCCL_DEBUG=INFO  # Enable debug logging
export NCCL_DEBUG_SUBSYS=INIT,NET,ENV  # Debug all aspects

if [ "$NNODES" -eq 1 ]; then
    echo "Single-node training - using local communication only"
    # For single node, disable network entirely, use only local GPU communication
    export NCCL_IB_DISABLE=1  # No InfiniBand needed for single node
    export NCCL_P2P_LEVEL=NVL  # Use NVLink/PCIe only
    # Don't set NCCL_SOCKET_IFNAME - use localhost loopback for bootstrap
else
    echo "Multi-node training - configuring network"
    # export NCCL_IB_DISABLE=1  # Disable IB for troubleshooting

    # CRITICAL: Don't specify NCCL_SOCKET_IFNAME, let NCCL auto-detect based on MASTER_ADDR
    # This way NCCL will automatically choose the interface on the same subnet as MASTER_ADDR
    # Just exclude problematic interfaces
    # export NCCL_SOCKET_IFNAME=^lo,docker,virbr,veth,br-,flannel,cni,enp,ib
    export NCCL_SOCKET_IFNAME=^lo,docker,virbr,veth,br-,flannel,cni,enp
    export NCCL_NET_GDR_LEVEL=0  # Disable GPU Direct RDMA
    export NCCL_IGNORE_DISABLED_P2P=1
fi

# Performance optimizations
export NCCL_P2P_DISABLE=0  # Enable P2P
export NCCL_SHM_DISABLE=0  # Enable shared memory
export NCCL_NVLS_ENABLE=0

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