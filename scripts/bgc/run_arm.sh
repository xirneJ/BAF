#!/usr/bin/env bash
# Launch one BGC experiment arm from the experiment registry.
#
# The arm runs in the launcher's normal (non-direct) mode, so every arm gets its
# own reproducible experiment directory under ${env.project_path}/experiments/
# with the code snapshot, merged config and resumable training command.
#
# Usage:
#   bash scripts/bgc/run_arm.sh <experiment_name> <num_gpus> <max_steps> [extra hydra overrides...]
#
# Examples:
#   # Stage-0 smoke run (1 GPU, 300 steps, BGC enabled)
#   bash scripts/bgc/run_arm.sh alphaflow-bgc-delta-01-latentspace-B-2 1 300 \
#       training.dp.strategy=null
#
#   # Stage-1 pilot arm (8 GPUs, 10k steps, weight decay-free original objective)
#   bash scripts/bgc/run_arm.sh alphaflow-original-total-latentspace-B-2 8 10000 \
#       training.freqs.snapshot=5000
#
# Environment knobs:
#   PYTHON_BIN=python          interpreter used to call infra/launch.py
#   SKIP_LATENTS=1             do not re-run the latent pre-extraction command
#                              (set after the latents have been extracted once)
#   QUIET=1                    quiet_launch=true
#
# Notes:
# - All expensive in-training evaluation is disabled by default; evaluate saved
#   checkpoints offline with scripts/bgc/eval_arm.sh instead.
# - Extra overrides are appended last, so they win over the defaults below.

set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "Usage: bash scripts/bgc/run_arm.sh <experiment_name> <num_gpus> <max_steps> [extra hydra overrides...]" >&2
    exit 2
fi

EXP_NAME="$1"
NUM_GPUS="$2"
MAX_STEPS="$3"
shift 3

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON_BIN:-python}"

OVERRIDES=(
    "num_gpus=${NUM_GPUS}"
    "training.max_steps=${MAX_STEPS}"
    "wandb.enabled=false"
    "training.freqs.metrics=null"
    "training.freqs.metrics_rare=null"
    "training.freqs.metrics_final=[]"
    "training.freqs.save_samples=null"
    "training.freqs.loss_per_sigma=null"
    "training.freqs.loss_val=null"
    "training.freqs.snapshot_latest=2000"
)

if [ "${SKIP_LATENTS:-0}" = "1" ]; then
    OVERRIDES+=("pre_extract_latents.cmd.ignore=true")
fi

if [ "${QUIET:-0}" = "1" ]; then
    OVERRIDES+=("quiet_launch=true")
fi

echo "=== launching: ${EXP_NAME} (gpus=${NUM_GPUS}, max_steps=${MAX_STEPS}) ==="
echo "=== repo: ${ROOT} ==="
printf '=== overrides:'; printf ' %s' "${OVERRIDES[@]}"; printf ' %s\n' "$@"; echo "==="

exec "${PYTHON_BIN}" infra/launch.py "${EXP_NAME}" "${OVERRIDES[@]}" "$@"
