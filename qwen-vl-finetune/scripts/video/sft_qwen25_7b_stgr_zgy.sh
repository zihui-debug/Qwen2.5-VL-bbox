#!/bin/bash
#
# One-click Train + Eval + Visualization script for Qwen2.5-VL-7B with freeze fine-tuning.
# Usage: bash scripts/video/sft_qwen25_7b_stgr_zgy.sh [nnodes] [node_rank] [master_addr] [master_port] [nproc_per_node]
#

set -e

# conda init
# conda activate /softhome/zhengshurong/data/miniconda3/envs/longvt
# ============================================================
# Section 1: Configuration
# ============================================================

# --- Experiment naming ---
#EXPERIMENT_NAME="Qwen2.5-VL-7B-Instruct-stgr-tune_llm-lr1e-5-epo5"
EXPERIMENT_NAME="Qwen2.5-VL-7B-Instruct-stgr-turn_llm_freeze25_freeze_mlp-lr1e-5-epo3"
#EXPERIMENT_NAME="Qwen2.5-VL-7B-Instruct-stgr-turn_llm_freeze25_freeze_mlp_openvit-lr1e-5-epo5"
#EXPERIMENT_NAME="Qwen2.5-VL-7B-Instruct-stgr-turn_llm_freeze25_freeze_mlp_videoespresso_stgr_singleturn-lr1e-5-epo1"
#EXPERIMENT_NAME="Qwen3-VL-8B-Instruct-stgr-tune_llm_freeze32_mlp-lr1e-5-epo5"
#EXPERIMENT_NAME="Qwen2.5-VL-7B-Instruct-stgr-turn_llm_freeze25-lr1e-5-epo5"
OUTPUT_DIR=./checkpoints/video/${EXPERIMENT_NAME}

# --- Distributed training configuration ---
NNODES=${1:-${NNODES:-1}}
NODE_RANK=${2:-${NODE_RANK:-0}}
MASTER_ADDR=${3:-${MASTER_ADDR:-"127.0.0.1"}}
MASTER_PORT=${4:-${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}}
NPROC_PER_NODE=${5:-${NPROC_PER_NODE:-8}}

# Validate multi-node configuration
if [ "$NNODES" -gt 1 ] && [ "$MASTER_ADDR" == "127.0.0.1" ]; then
    echo "ERROR: Multi-node training requires a valid MASTER_ADDR!"
    echo "Usage for multi-node: bash $0 <nnodes> <node_rank> <master_addr> <master_port> <nproc_per_node>"
    exit 1
fi

# --- Model configuration ---
MODEL_PATH=/softhome/zhengshurong/data/hf_cache/Qwen/Qwen2.5-VL-7B-Instruct
#MODEL_PATH=/data_gpu/gyzhou/model/Qwen/Qwen3-VL-8B-Instruct
DEEPSPEED_CONFIG=./scripts/zero2.json
MAX_PIXELS=451584
MIN_PIXELS=12544
MODEL_MAX_LENGTH=16384

# --- Freeze configuration ---
# Strategy: ViT frozen, merger frozen, first 3 LLM layers frozen, LLM mlp frozen.
#           Trainable: self_attn + layernorms in layers 3-27, final norm.
TUNE_MM_VISION=False                # False = freeze ViT
TUNE_MM_MLP=False                   # False = freeze merger/MLP projector
TUNE_MM_LLM=True                    # Train LLM selectively via FREEZE_* below
FREEZE_TRAINABLE_LAYERS=25          # Last 25 layers trainable (layers 3-27 for 28-layer model)
FREEZE_TRAINABLE_MODULES="self_attn,input_layernorm,post_attention_layernorm"  # mlp stays frozen
FREEZE_EXTRA_MODULES="norm"         # Also keep final model.norm trainable

# --- Dataset configuration ---
DATASETS=self_holmes_multiturn,self_longvideoreason_caption,openo3video_stgr_singleturn,self_longvideoreason_multiturn,videoespresso_stgr_singleturn
# self_holmes_caption
# --- Training hyperparameters ---
LR=1e-5
BATCH_SIZE=1
GRAD_ACCUM_STEPS=4
NUM_EPOCHS=1
WARMUP_RATIO=0.03
WEIGHT_DECAY=0
MAX_GRAD_NORM=1
LR_SCHEDULER=cosine
SAVE_STEPS=1000
SAVE_TOTAL_LIMIT=10

# --- Eval configuration ---
# Normal eval: instruction following & general ability regression check
EVAL_SCRIPT="/data_gpu/gyzhou/prj/lmms-eval/examples/models/vidvllm_task_parallel.sh"
EVAL_TASKS="video_holmes,lvbench,videomme_format,vsibench_format"
# Multiturn eval: check if multiturn capability improved
EVAL_SCRIPT_MULTITURN="/data_gpu/gyzhou/prj/lmms-eval/examples/models/vidvllm_task_parallel_multiturn.sh"
EVAL_TASKS_MULTITURN="video_holmes_multiturn,video_mmmu_multiturn"

EVAL_WORKDIR="/data_gpu/gyzhou/prj/lmms-eval"

# --- Conda environment paths ---
EVAL_CONDA_BASE="/share_data/gyzhou/anaconda3"
EVAL_CONDA_ENV_PATH="/share_data/gyzhou/anaconda3/envs/al"

# --- Training entry point ---
ENTRY_FILE=qwenvl/train/train_qwen.py

# --- Log configuration ---
mkdir -p ${OUTPUT_DIR}/logs
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
# Use absolute path so tee works correctly regardless of later pushd/popd calls
LOG_FILE="$(realpath ${OUTPUT_DIR})/logs/train_node${NODE_RANK}_${TIMESTAMP}.log"

# ============================================================
# Section 2: Training
# ============================================================

echo "=========================================="
echo "Training Configuration"
echo "=========================================="
echo "EXPERIMENT: ${EXPERIMENT_NAME}"
echo "MASTER_ADDR: ${MASTER_ADDR}"
echo "MASTER_PORT: ${MASTER_PORT}"
echo "NNODES: ${NNODES}"
echo "NODE_RANK: ${NODE_RANK}"
echo "NPROC_PER_NODE: ${NPROC_PER_NODE}"
echo "WORLD_SIZE: $((NNODES * NPROC_PER_NODE))"
echo "OUTPUT_DIR: ${OUTPUT_DIR}"
echo "LOG_FILE: ${LOG_FILE}"
echo "FREEZE_TRAINABLE_LAYERS: ${FREEZE_TRAINABLE_LAYERS}"
echo "FREEZE_TRAINABLE_MODULES: ${FREEZE_TRAINABLE_MODULES}"
echo "FREEZE_EXTRA_MODULES: ${FREEZE_EXTRA_MODULES}"
echo "=========================================="

# NCCL configuration
if [ "$NNODES" -eq 1 ]; then
    echo "Single-node training - using local communication only"
    export NCCL_IB_DISABLE=1
    export NCCL_P2P_LEVEL=NVL
else
    echo "Multi-node training - configuring network"
    export NCCL_SOCKET_IFNAME=^lo,docker,virbr,veth,br-,flannel,cni,enp
    export NCCL_NET_GDR_LEVEL=0
    export NCCL_IGNORE_DISABLED_P2P=1
fi

export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0
export NCCL_NVLS_ENABLE=0

# Fix torchinductor cache permission issue (old cache dir owned by stale uid)
export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER}_$(id -u)"

# Training arguments
TRAIN_ARGS="
    --deepspeed ${DEEPSPEED_CONFIG} \
    --model_name_or_path ${MODEL_PATH} \
    --dataset_use ${DATASETS} \
    --data_flatten True \
    --tune_mm_vision ${TUNE_MM_VISION} \
    --tune_mm_mlp ${TUNE_MM_MLP} \
    --tune_mm_llm ${TUNE_MM_LLM} \
    ${FREEZE_TRAINABLE_LAYERS:+--freeze_trainable_layers ${FREEZE_TRAINABLE_LAYERS}} \
    ${FREEZE_TRAINABLE_MODULES:+--freeze_trainable_modules ${FREEZE_TRAINABLE_MODULES}} \
    ${FREEZE_EXTRA_MODULES:+--freeze_extra_modules ${FREEZE_EXTRA_MODULES}} \
    --bf16 \
    --output_dir ${OUTPUT_DIR} \
    --num_train_epochs ${NUM_EPOCHS} \
    --per_device_train_batch_size ${BATCH_SIZE} \
    --per_device_eval_batch_size $((BATCH_SIZE*2)) \
    --gradient_accumulation_steps ${GRAD_ACCUM_STEPS} \
    --max_pixels ${MAX_PIXELS} \
    --min_pixels ${MIN_PIXELS} \
    --eval_strategy no \
    --save_strategy steps \
    --save_steps ${SAVE_STEPS} \
    --save_total_limit ${SAVE_TOTAL_LIMIT} \
    --learning_rate ${LR} \
    --weight_decay ${WEIGHT_DECAY} \
    --warmup_ratio ${WARMUP_RATIO} \
    --max_grad_norm ${MAX_GRAD_NORM} \
    --lr_scheduler_type ${LR_SCHEDULER} \
    --logging_steps 1 \
    --model_max_length ${MODEL_MAX_LENGTH} \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --run_name ${EXPERIMENT_NAME} \
    --report_to tensorboard"

echo "[$(date)] Starting training..."
torchrun --nproc_per_node=${NPROC_PER_NODE} \
         --nnodes=${NNODES} \
         --node_rank=${NODE_RANK} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         ${ENTRY_FILE} ${TRAIN_ARGS} 2>&1 | tee ${LOG_FILE}

TRAIN_EXIT_CODE=${PIPESTATUS[0]}
if [ ${TRAIN_EXIT_CODE} -ne 0 ]; then
    echo "[$(date)] Training failed with exit code ${TRAIN_EXIT_CODE}. Aborting."
    exit ${TRAIN_EXIT_CODE}
fi
echo "[$(date)] Training completed successfully."

# ============================================================
# Section 3: Determine model path for evaluation
# ============================================================

# The final HuggingFace model (with config.json) is saved directly to OUTPUT_DIR
# by safe_save_model_for_hf_trainer at the end of training.
# Note: checkpoint-* dirs are DeepSpeed format (for resume training), they may
# not contain config.json and cannot be loaded directly for inference.
EVAL_MODEL_PATH=$(realpath ${OUTPUT_DIR})

echo "[$(date)] Using model at: ${EVAL_MODEL_PATH}"

# ============================================================
# Section 4: Evaluation (normal tasks + multiturn tasks)
# ============================================================

# Activate eval conda environment
eval "$(${EVAL_CONDA_BASE}/bin/conda shell.bash hook)"
conda activate ${EVAL_CONDA_ENV_PATH}

# Fix torchinductor cache permission issue (stale UID on old cache dir)
export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER}_$(id -u)"
mkdir -p "${TORCHINDUCTOR_CACHE_DIR}" 2>/dev/null || true

EVAL_LOG="$(realpath ${OUTPUT_DIR})/logs/eval_${TIMESTAMP}.log"
EVAL_LOG_MULTITURN="$(realpath ${OUTPUT_DIR})/logs/eval_multiturn_${TIMESTAMP}.log"

# --- 4a: Normal eval (instruction following & general ability) ---
if [ -f "${EVAL_SCRIPT}" ]; then
    echo "[$(date)] Starting normal evaluation..."
    echo "Eval script: ${EVAL_SCRIPT}"
    echo "Eval tasks: ${EVAL_TASKS}"

    pushd ${EVAL_WORKDIR} > /dev/null
    bash ${EVAL_SCRIPT} \
        ${EVAL_MODEL_PATH} \
        "${EVAL_TASKS}" \
        "${EXPERIMENT_NAME}" 2>&1 | tee ${EVAL_LOG}
    EVAL_EXIT_CODE=${PIPESTATUS[0]}
    popd > /dev/null

    if [ ${EVAL_EXIT_CODE} -ne 0 ]; then
        echo "[$(date)] Normal evaluation failed with exit code ${EVAL_EXIT_CODE}."
    else
        echo "[$(date)] Normal evaluation completed successfully."
    fi
else
    echo "[$(date)] Normal eval script not found at ${EVAL_SCRIPT}, skipping."
fi

# --- Clean up GPU processes before multiturn eval ---
# vLLM engine subprocesses may linger after the main process exits.
# Wait until GPU memory is released before starting the next eval.
echo "[$(date)] Waiting for GPU processes from normal eval to fully exit..."
for i in $(seq 1 30); do
    GPU_PROCS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -v "^$" | wc -l)
    if [ "$GPU_PROCS" -eq 0 ]; then
        echo "[$(date)] All GPU processes exited."
        break
    fi
    echo "[$(date)] Still $GPU_PROCS GPU process(es) running, waiting... ($i/30)"
    sleep 5
done
sleep 5

# --- 4b: Multiturn eval (multiturn capability improvement) ---
if [ -f "${EVAL_SCRIPT_MULTITURN}" ]; then
    echo "[$(date)] Starting multiturn evaluation..."
    echo "Eval script: ${EVAL_SCRIPT_MULTITURN}"
    echo "Eval tasks: ${EVAL_TASKS_MULTITURN}"

    pushd ${EVAL_WORKDIR} > /dev/null
    bash ${EVAL_SCRIPT_MULTITURN} \
        ${EVAL_MODEL_PATH} \
        "${EVAL_TASKS_MULTITURN}" \
        "${EXPERIMENT_NAME}_multiturn" 2>&1 | tee ${EVAL_LOG_MULTITURN}
    EVAL_MT_EXIT_CODE=${PIPESTATUS[0]}
    popd > /dev/null

    if [ ${EVAL_MT_EXIT_CODE} -ne 0 ]; then
        echo "[$(date)] Multiturn evaluation failed with exit code ${EVAL_MT_EXIT_CODE}."
    else
        echo "[$(date)] Multiturn evaluation completed successfully."
    fi
else
    echo "[$(date)] Multiturn eval script not found at ${EVAL_SCRIPT_MULTITURN}, skipping."
fi

# ============================================================
# Section 5: Bbox visualization + quantitative metrics
# ============================================================

# Results are saved in logs_vidvllm/ (NOT results/)
LOGS_VIDVLLM="${EVAL_WORKDIR}/logs_vidvllm"

# -- 5a: Per-experiment multiturn visualization --
MT_SAMPLES_DIR="${LOGS_VIDVLLM}/${EXPERIMENT_NAME}_multiturn"
ABS_OUTPUT_DIR="$(realpath ${OUTPUT_DIR})"
VIZ_LOG="${ABS_OUTPUT_DIR}/logs/visualize_${TIMESTAMP}.log"

if [ -d "${MT_SAMPLES_DIR}" ]; then
    echo "[$(date)] Running bbox visualization (multiturn results)..."
    pushd "${EVAL_WORKDIR}" > /dev/null
    python -m lmms_eval.visualize_bbox \
        --samples_dir "${MT_SAMPLES_DIR}" \
        --output_dir "${ABS_OUTPUT_DIR}/visualizations_multiturn" \
        --max_samples 20 2>&1 | tee "${VIZ_LOG}"
    popd > /dev/null
    echo "[$(date)] Visualization complete. Output: ${ABS_OUTPUT_DIR}/visualizations_multiturn"
else
    echo "[$(date)] No multiturn results at ${MT_SAMPLES_DIR}, skipping visualization."
fi

# -- 5b: Quantitative bbox metrics (single experiment, with GT) --
METRICS_OUTPUT="${ABS_OUTPUT_DIR}/bbox_metrics_${TIMESTAMP}"
METRICS_LOG="${ABS_OUTPUT_DIR}/logs/metrics_${TIMESTAMP}.log"
mkdir -p "${METRICS_OUTPUT}"

echo "[$(date)] Running bbox metrics analysis..."
pushd "${EVAL_WORKDIR}" > /dev/null
python -m lmms_eval.analyze_bbox_metrics \
    --logs_dir "${LOGS_VIDVLLM}" \
    --experiments "${EXPERIMENT_NAME}" \
    --task video_holmes_multiturn \
    --output_dir "${METRICS_OUTPUT}" \
    --num_vis_samples 50 \
    --gt_endpoint 10.96.11.3:8081 \
    --gt_model_name Qwen3-VL-30B-A3B-Instruct \
    --gt_api_key 123456 \
    --num_gt_samples 200 \
    --gt_concurrency 16 \
    --seed 42 2>&1 | tee "${METRICS_LOG}"
METRICS_EXIT=${PIPESTATUS[0]}
popd > /dev/null

if [ ${METRICS_EXIT} -ne 0 ]; then
    echo "[$(date)] Metrics analysis failed (exit ${METRICS_EXIT})."
else
    echo "[$(date)] Metrics saved to ${METRICS_OUTPUT}"
fi

echo "[$(date)] All done! Experiment: ${EXPERIMENT_NAME}"
