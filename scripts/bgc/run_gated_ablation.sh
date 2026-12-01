#!/usr/bin/env bash
# Gated-BGC ablation: train one or more arms with `max_abs_cosine` enabled, then
# evaluate FID at NFE1/2. Only compensates when |cos(g_D, g_I)| is below the gate,
# so near-opposed gradient steps fall back to the original g_D + g_I.
#
# Usage:
#   bash scripts/bgc/run_gated_ablation.sh              # gates 0.7 and 0.5
#   bash scripts/bgc/run_gated_ablation.sh 0.6          # a single gate
#
# Environment knobs:
#   STEPS=20000        training steps per arm
#   NUM_SAMPLES=10000  generated samples for FID (10000 or 50000)
#   GEN_BATCH=4        generation batch size (shared GPU friendly)
#   BASE_EXP           experiment registry entry to inherit from
#                      (default: alphaflow-bgc-delta-01-latentspace-B-2)

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p data/logs data/results

STEPS="${STEPS:-20000}"
NUM_SAMPLES="${NUM_SAMPLES:-10000}"
GEN_BATCH="${GEN_BATCH:-4}"
BASE_EXP="${BASE_EXP:-alphaflow-bgc-delta-01-latentspace-B-2}"

GATES=("$@")
if [ "${#GATES[@]}" -eq 0 ]; then
    GATES=(0.7 0.5)
fi

COMMON=(
    training.dp.strategy=null
    dataset.batch_size=8 dataset.batch_gpu=8 dataset.src_val=null
    model.dim=384 model.num_heads=6 model.num_samples_to_estimate_stats=256
    training.freqs.snapshot=null training.freqs.snapshot_latest=null
    loss.alpha.initial_value=0.5 loss.ratio_fm.initial_value=0.5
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

for GATE in "${GATES[@]}"; do
    TAG="gated$(echo "$GATE" | tr -d '.')"
    STEP_STR=$(printf '%08d' "$STEPS")
    echo "=================== ${TAG} (gate=${GATE}, ${STEPS} steps) ==================="

    wait_gpu
    SKIP_LATENTS=1 bash scripts/bgc/run_arm.sh "$BASE_EXP" 1 "$STEPS" "${COMMON[@]}" \
        ignore_uncommited_changes=true \
        loss.gradient_compensation.max_abs_cosine="$GATE" \
        || { echo "[WARN] training failed: ${TAG}"; continue; }

    SNAP=$(ls -t experiments/*bgc-delta-01*/output/snapshot-${STEP_STR}.pt 2>/dev/null | head -1)
    if [ -z "$SNAP" ]; then
        echo "[WARN] no snapshot for ${TAG}"
        continue
    fi
    echo "=== evaluating ${TAG} -> ${SNAP}"

    wait_gpu
    SKIP_IF_EXISTS=1 GEN_BATCH="$GEN_BATCH" METRICS='[fid10k_full]' \
        OUT_ROOT="${ROOT}/data/generate/gated-ablation" \
        bash scripts/bgc/eval_arm.sh "$SNAP" "pilot${STEPS}-${TAG}" "$NUM_SAMPLES" 1 \
        || echo "[WARN] evaluation failed: ${TAG}"
done

echo "=== ALL GATES DONE ==="
python scripts/bgc/collect_fid.py --root data || true
