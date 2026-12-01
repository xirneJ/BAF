#!/usr/bin/env bash
# Run one ablation arm with extra Hydra overrides, then evaluate FID at NFE1/2.
#
# Usage:
#   bash scripts/bgc/run_ablation_arm.sh <tag> [steps] [extra overrides...]
#
# Examples:
#   # progress-guarded BGC: keep >=50% first-order progress on both objectives
#   bash scripts/bgc/run_ablation_arm.sh pg05 20000 \
#       loss.gradient_compensation.strategy=progress_guard \
#       loss.gradient_compensation.progress_floor=0.5
#
#   # gated BGC
#   bash scripts/bgc/run_ablation_arm.sh gate07 20000 \
#       loss.gradient_compensation.max_abs_cosine=0.7
#
# Environment knobs:
#   BASE_EXP=alphaflow-bgc-delta-01-latentspace-B-2  registry entry to inherit
#   GEN_BATCH=4  generation batch size (shared GPU friendly)

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p data/logs data/results

if [ "$#" -lt 1 ]; then
    echo "Usage: bash scripts/bgc/run_ablation_arm.sh <tag> [steps] [extra overrides...]" >&2
    exit 2
fi

TAG="$1"
STEPS="${2:-20000}"
if [ "$#" -ge 2 ]; then
    shift 2
else
    shift 1
fi
STEP_STR=$(printf '%08d' "$STEPS")
BASE_EXP="${BASE_EXP:-alphaflow-bgc-delta-01-latentspace-B-2}"

COMMON=(
    training.dp.strategy=null
    dataset.batch_size=8 dataset.batch_gpu=8 dataset.src_val=null
    model.dim=384 model.num_heads=6 model.num_samples_to_estimate_stats=256
    training.freqs.snapshot=null training.freqs.snapshot_latest=null
    loss.alpha.initial_value=0.5 loss.ratio_fm.initial_value=0.5
    ignore_uncommited_changes=true
)

wait_gpu() {
    while :; do
        free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
        if [ "${free:-0}" -ge 6000 ]; then
            echo "=== GPU free: ${free} MiB"
            return 0
        fi
        echo "=== waiting for GPU... free=${free:-0} MiB"
        sleep 60
    done
}

echo "=================== ${TAG} (${STEPS} steps) ==================="
wait_gpu
START_TS=$(date +%s)
SKIP_LATENTS=1 bash scripts/bgc/run_arm.sh "$BASE_EXP" 1 "$STEPS" "${COMMON[@]}" "$@" \
    || { echo "[WARN] training failed: ${TAG}"; exit 1; }

# Find the snapshot produced by *this* run (not a concurrently running one).
START_DATE=$(date -d "@${START_TS}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)
if [ -n "$START_DATE" ]; then
    SNAP=$(find experiments -name "snapshot-${STEP_STR}.pt" -newermt "$START_DATE" 2>/dev/null | head -1)
else
    SNAP=$(ls -t experiments/*bgc-delta-01*/output/snapshot-${STEP_STR}.pt 2>/dev/null | head -1)
fi
if [ -z "$SNAP" ]; then
    echo "[WARN] no snapshot for ${TAG}"
    exit 1
fi

echo "=== evaluating ${TAG} -> ${SNAP}"
wait_gpu
SKIP_IF_EXISTS=1 GEN_BATCH="${GEN_BATCH:-4}" METRICS='[fid10k_full]' \
    OUT_ROOT="${ROOT}/data/generate/ablation" \
    bash scripts/bgc/eval_arm.sh "$SNAP" "pilot${STEPS}-${TAG}" 10000 1 \
    || echo "[WARN] evaluation failed: ${TAG}"

echo "=== ${TAG} DONE ==="
python scripts/bgc/collect_fid.py --root data || true
