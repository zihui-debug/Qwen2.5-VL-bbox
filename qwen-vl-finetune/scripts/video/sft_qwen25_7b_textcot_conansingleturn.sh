#!/bin/bash

# Distributed training configuration
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NNODES=${WORLD_SIZE:-1}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}

# DeepSpeed configuration
deepspeed=./scripts/zero3.json

# Model configuration
llm=/softhome/zhengshurong/data/project/Qwen2.5-VL/qwen-vl-finetune/checkpoints/Qwen2.5-VL-7B-Instruct-video_r1_video_image165k-longvideoreason51k-rewatch47k-textcot-sft-lr5e-5-bs32  # Using HuggingFace model ID

# Training hyperparameters
lr=5e-5
batch_size=1
grad_accum_steps=4

# Training entry point
entry_file=qwenvl/train/train_qwen.py

# Dataset configuration (replace with public dataset names)
# datasets=video_r1_video_text_cot,video_r1_image_text_cot,longvideo_reason_text_cot,rewatch_text_cot
datasets=conan_cot_singleturn_userprompt_videofirst

# Output configuration
run_name="Qwen2.5-VL-7B-Instruct-video_r1_video_image165k-longvideoreason51k-rewatch47k-textcot-sft-lr5e-5-bs32-conan_singleturn25k-sft-lr5e-5-bs32"
# output_dir=./checkpoints/video/Qwen2.5-VL-7B-Instruct-video_r1_video_image165k-longvideoreason51k-rewatch47k-textcot-sft-lr5e-5-bs32
output_dir=./checkpoints/video/Qwen2.5-VL-7B-Instruct-video_r1_video_image165k-longvideoreason51k-rewatch47k-textcot-sft-lr5e-5-bs32-conan_singleturn25k-sft-lr5e-5-bs32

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
    --save_steps 2000 \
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

# Launch training
# torchrun --nproc_per_node=${NPROC_PER_NODE} \
#          --master_addr=${MASTER_ADDR} \
#          --master_port=${MASTER_PORT} \
#          ${entry_file} ${args}

deepspeed --hostfile=host_file \
    ${entry_file} \
    ${args} \
    --logging_steps 1