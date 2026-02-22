#!/bin/bash
# Standalone visualization script for 4 stgr experiments.
# Runs lmms_eval.visualize_bbox on already-completed eval results.
#
# Usage: bash scripts/video/run_visualize_zgy.sh

set -e

EVAL_CONDA_BASE="/share_data/gyzhou/anaconda3"
EVAL_CONDA_ENV_PATH="/share_data/gyzhou/anaconda3/envs/al"
EVAL_WORKDIR="/data_gpu/gyzhou/prj/lmms-eval"
LOGS_VIDVLLM="${EVAL_WORKDIR}/logs_vidvllm"
# Use absolute path for checkpoint base
CKPT_BASE="$(realpath ./checkpoints/video)"

EXPERIMENT_NAMES=(
    "Qwen2.5-VL-7B-Instruct-stgr-tune_llm-lr1e-5-epo5"
    "Qwen2.5-VL-7B-Instruct-stgr-turn_llm_freeze25_freeze_mlp_openvit-lr1e-5-epo5"
    "Qwen2.5-VL-7B-Instruct-stgr-turn_llm_freeze25_freeze_mlp-lr1e-5-epo5"
    "Qwen2.5-VL-7B-Instruct-stgr-turn_llm_freeze25-lr1e-5-epo5"
)

# Activate eval conda environment
eval "$(${EVAL_CONDA_BASE}/bin/conda shell.bash hook)"
conda activate ${EVAL_CONDA_ENV_PATH}

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

for EXP in "${EXPERIMENT_NAMES[@]}"; do
    MT_EXP="${EXP}_multiturn"
    SAMPLES_DIR="${LOGS_VIDVLLM}/${MT_EXP}"

    echo "=========================================="
    echo "[$(date)] Visualizing multiturn: ${MT_EXP}"
    echo "=========================================="

    if [ ! -d "${SAMPLES_DIR}" ]; then
        echo "[$(date)] No samples dir at ${SAMPLES_DIR}, skipping."
        echo ""
        continue
    fi

    # Use absolute paths so they remain valid after pushd
    OUTPUT_DIR="${CKPT_BASE}/${EXP}/visualizations_multiturn"
    VIZ_LOG="${CKPT_BASE}/${EXP}/logs/visualize_multiturn_${TIMESTAMP}.log"

    mkdir -p "${OUTPUT_DIR}"
    mkdir -p "$(dirname ${VIZ_LOG})"

    pushd "${EVAL_WORKDIR}" > /dev/null
    python -m lmms_eval.visualize_bbox \
        --samples_dir "${SAMPLES_DIR}" \
        --output_dir "${OUTPUT_DIR}" \
        --max_samples 10 2>&1 | tee "${VIZ_LOG}"
    VIZ_EXIT=${PIPESTATUS[0]}
    popd > /dev/null

    if [ ${VIZ_EXIT} -ne 0 ]; then
        echo "[$(date)] Visualization FAILED for ${MT_EXP} (exit ${VIZ_EXIT})."
    else
        echo "[$(date)] Done. Output: ${OUTPUT_DIR}"
    fi
    echo ""
done

echo "[$(date)] All visualizations complete."

# ============================================================
# Section 2: Cross-experiment quantitative metrics + uniform vis
# ============================================================
echo ""
echo "=========================================="
echo "[$(date)] Running cross-experiment bbox metrics analysis..."
echo "=========================================="

CROSS_OUTPUT="${CKPT_BASE}/stgr_bbox_analysis_${TIMESTAMP}"
CROSS_LOG="${CKPT_BASE}/stgr_bbox_analysis_${TIMESTAMP}/analyze.log"
mkdir -p "${CROSS_OUTPUT}"

pushd "${EVAL_WORKDIR}" > /dev/null
python -m lmms_eval.analyze_bbox_metrics \
    --logs_dir "${LOGS_VIDVLLM}" \
    --experiments \
        "Qwen2.5-VL-7B-Instruct-stgr-tune_llm-lr1e-5-epo5" \
        "Qwen2.5-VL-7B-Instruct-stgr-turn_llm_freeze25_freeze_mlp_openvit-lr1e-5-epo5" \
        "Qwen2.5-VL-7B-Instruct-stgr-turn_llm_freeze25_freeze_mlp-lr1e-5-epo5" \
        "Qwen2.5-VL-7B-Instruct-stgr-turn_llm_freeze25-lr1e-5-epo5" \
    --task video_holmes_multiturn \
    --output_dir "${CROSS_OUTPUT}" \
    --num_vis_samples 100 \
    --seed 42 2>&1 | tee "${CROSS_LOG}"
CROSS_EXIT=${PIPESTATUS[0]}
popd > /dev/null

if [ ${CROSS_EXIT} -ne 0 ]; then
    echo "[$(date)] Cross-experiment analysis FAILED (exit ${CROSS_EXIT})."
else
    echo "[$(date)] Cross-experiment analysis done. Output: ${CROSS_OUTPUT}"
fi
