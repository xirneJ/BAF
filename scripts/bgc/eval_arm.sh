#!/usr/bin/env bash
# Generate samples for one checkpoint and compute FID / DINO-FID (FDD) / FCD
# for 1-NFE and 2-NFE sampling.
#
# This wraps the exact commands from the AlphaFlow README for a single
# checkpoint, so the numbers are directly comparable to the released B/2 table.
#
# Usage:
#   bash scripts/bgc/eval_arm.sh <snapshot_path> <tag> [num_samples] [num_gpus]
#
# Arguments:
#   snapshot_path   path to snapshot-XXXXXXXX.pt (EMA weights are used)
#   tag             short name used for the output directories, e.g. bgc-d01-10k
#   num_samples     generated samples, 10000 or 50000 (default: 50000)
#   num_gpus        generation/evaluation world size (default: 8)
#
# Environment knobs:
#   OUT_ROOT=data/generate/bgc-eval    where generated samples land
#   GEN_BATCH=32                       generation batch size per GPU
#   SKIP_IF_EXISTS=1                   skip generation when all samples exist
#   ONLY_NFE=1                         only evaluate one NFE (e.g. "1" or "2")
#
# Results: ${OUT_ROOT}/<tag>-<nfe>-NFE/metrics.json

set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: bash scripts/bgc/eval_arm.sh <snapshot_path> <tag> [num_samples] [num_gpus]" >&2
    exit 2
fi

SNAPSHOT="$(realpath "$1")"
TAG="$2"
NUM_SAMPLES="${3:-50000}"
NUM_GPUS="${4:-8}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export TORCH_HOME="${TORCH_HOME:-${ROOT}/.cache/torch}"
export HF_HOME="${HF_HOME:-${ROOT}/.cache/huggingface}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
mkdir -p "$TORCH_HOME" "$HF_HOME"

OUT_ROOT="${OUT_ROOT:-${ROOT}/data/generate/bgc-eval}"
GEN_BATCH="${GEN_BATCH:-8}"
ONLY_NFE="${ONLY_NFE:-}"

if [ "$NUM_SAMPLES" = "50000" ]; then
    METRIC_SUFFIX="50k"
elif [ "$NUM_SAMPLES" = "10000" ]; then
    METRIC_SUFFIX="10k"
else
    echo "num_samples must be 10000 or 50000 (got ${NUM_SAMPLES})" >&2
    exit 2
fi
# Override with e.g. METRICS='[fid10k_full]' if some detectors are unavailable.
METRICS="${METRICS:-[fid${METRIC_SUFFIX}_full,dinofid${METRIC_SUFFIX}_full,fcd${METRIC_SUFFIX}_full]}"
LAST_SEED=$((NUM_SAMPLES - 1))

for NFE in 1 2; do
    if [ -n "$ONLY_NFE" ] && [ "$NFE" != "$ONLY_NFE" ]; then
        continue
    fi
    GEN_DIR="${OUT_ROOT}/${TAG}-${NFE}-NFE"
    mkdir -p "$GEN_DIR"

    EXTRA=()
    if [ "${SKIP_IF_EXISTS:-0}" = "1" ]; then
        EXTRA+=("skip_if_exists=true")
    fi

    echo "=== [${TAG}] generating ${NUM_SAMPLES} samples, ${NFE}-NFE -> ${GEN_DIR} ==="
    torchrun --max-restarts=0 --standalone --nproc-per-node="${NUM_GPUS}" scripts/generate.py \
        ckpt.snapshot_path="${SNAPSHOT}" \
        output_dir="${GEN_DIR}" \
        seeds="0-${LAST_SEED}" \
        batch_size="${GEN_BATCH}" \
        sampling=recflow \
        sampling.sigma_noise=1 \
        sampling.num_steps="${NFE}" \
        sampling.enable_trajectory_sampling=true \
        "${EXTRA[@]}"

    echo "=== [${TAG}] computing ${METRICS} for ${NFE}-NFE ==="
    torchrun --max-restarts=0 --standalone --nproc-per-node="${NUM_GPUS}" scripts/evaluate.py \
        "metrics=${METRICS}" \
        "dataset.resolution=[1,256,256]" \
        "dataset.src_val=null" \
        "gen_dataset.src=${GEN_DIR}" \
        "gen_dataset.src_val=null" \
        "gen_dataset.resolution=[1,256,256]" \
        "gen_dataset.label_shape=[]" \
        "save_path=${GEN_DIR}/metrics.json"

    # Keep the numbers even when the (large) generated images are deleted later.
    RESULTS_DIR="${ROOT}/data/results"
    mkdir -p "${RESULTS_DIR}"
    if cp "${GEN_DIR}/metrics.json" "${RESULTS_DIR}/${TAG}-${NFE}NFE-metrics.json" 2>/dev/null; then
        echo "=== saved metrics: ${RESULTS_DIR}/${TAG}-${NFE}NFE-metrics.json"
    fi
done
