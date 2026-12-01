#!/usr/bin/env bash
# Stage B-2: paper-size DiT-B/2 confirmation, to be run when the shared GPU has
# enough free memory (>=14 GB). Runs the baseline and one BGC arm at `STEPS`
# steps on the 100k-latent subset, then evaluates FID at NFE1/2.
#
# Usage:
#   nohup bash scripts/bgc/run_b2_stage.sh > data/logs/b2_stage.log 2>&1 &
#
# Environment knobs:
#   STEPS=20000          training steps per arm
#   NUM_SAMPLES=10000    generated samples for FID (10000 or 50000)
#   GEN_BATCH=4          generation batch size (shared GPU friendly)
#   EXTRA_OVERRIDES      extra Hydra overrides appended to the BGC arm only,
#                        e.g. "loss.gradient_compensation.max_abs_cosine=0.7"
#                        (must be passed as a single string)
#   MIN_FREE_MIB=14000   wait until this much GPU memory is free
#
# Notes: B-2 uses the registry default architecture (dim 768, 12 heads, 12 blocks);
# the latents were extracted at SD-VAE 32x32x4, so no dataset change is needed.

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
MIN_FREE_MIB="${MIN_FREE_MIB:-14000}"
STEP_STR=$(printf '%08d' "$STEPS")

COMMON=(
    training.dp.strategy=null
    dataset.batch_size=8 dataset.batch_gpu=8 dataset.src_val=null
    model.num_samples_to_estimate_stats=256
    training.freqs.snapshot=null training.freqs.snapshot_latest=null
    loss.alpha.initial_value=0.5 loss.ratio_fm.initial_value=0.5
    ignore_uncommited_changes=true
)

wait_gpu() {
    while :; do
        free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
        if [ "${free:-0}" -ge "$MIN_FREE_MIB" ]; then
            echo "=== GPU free: ${free} MiB"
            return 0
        fi
        echo "=== waiting for GPU (>= ${MIN_FREE_MIB} MiB, now ${free:-0} MiB)"
        sleep 120
    done
}

run_arm() {  # tag exp extra...
    local tag="$1" exp="$2"
    shift 2
    echo "=================== ${tag} (${STEPS} steps) ==================="
    wait_gpu
    SKIP_LATENTS=1 bash scripts/bgc/run_arm.sh "$exp" 1 "$STEPS" "${COMMON[@]}" "$@" \
        || { echo "[WARN] training failed: ${tag}"; return 1; }
    local snap
    snap=$(ls -t experiments/*dit_alphaflow-*/output/snapshot-${STEP_STR}.pt 2>/dev/null | head -1)
    if [ -z "$snap" ]; then
        echo "[WARN] no snapshot for ${tag}"
        return 1
    fi
    echo "=== evaluating ${tag} -> ${snap}"
    wait_gpu
    SKIP_IF_EXISTS=1 GEN_BATCH="$GEN_BATCH" METRICS='[fid10k_full]' \
        OUT_ROOT="${ROOT}/data/generate/b2-stage" \
        bash scripts/bgc/eval_arm.sh "$snap" "b2-${tag}" "$NUM_SAMPLES" 1 \
        || echo "[WARN] evaluation failed: ${tag}"
}

# baseline (BGC off) and BGC arm (default lower_bound; EXTRA_OVERRIDES can turn
# on gating / progress_guard).
run_arm baseline alphaflow-original-total-latentspace-B-2
# shellcheck disable=SC2086
run_arm bgc-d01 alphaflow-bgc-delta-01-latentspace-B-2 ${EXTRA_OVERRIDES:-}

echo "=== B-2 STAGE DONE ==="
python scripts/bgc/collect_fid.py --root data || true
