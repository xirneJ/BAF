#!/usr/bin/env bash
# Linux-side P0-B/P0-C engineering verification.
# This script does NOT launch formal experiments and does not modify checkpoints.
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
PYTHON="${PYTHON:-python}"
RANKS="${RANKS:-2}"
WORKERS="${WORKERS:-6}"

echo "[1/6] CPU test suite"
"$PYTHON" -m pytest -q tests p0/tests

echo "[2/6] multi-worker persistent DataLoader exact restore"
"$PYTHON" scripts/verify_p0c_multiwr_data.py --workers "$WORKERS" --persistent

echo "[3/6] CUDA RNG round-trip (GPU host only)"
if "$PYTHON" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)'; then
  "$PYTHON" scripts/verify_p0c_cuda_rng.py
else
  echo "CUDA_RNG_SKIPPED no CUDA device on this host"
fi

echo "[4/6] DDP rank-local RNG"
GPU_COUNT="$("$PYTHON" -c 'import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)')"
if [ "$GPU_COUNT" -ge "$RANKS" ]; then
  BACKEND=nccl
  echo "Using NCCL with ${GPU_COUNT} GPU(s) for ${RANKS} rank(s)"
else
  BACKEND=gloo
  echo "Using gloo CPU DDP for ${RANKS} rank(s); NCCL needs >= ${RANKS} GPUs (visible=${GPU_COUNT})"
fi
NPROC="$RANKS" "$PYTHON" -m torch.distributed.run \
  --standalone --nproc_per_node="$RANKS" scripts/verify_p0c_ddp_rng.py --backend "$BACKEND"

echo "[5/6] 53-config manifest (delta candidates remain explicit)"
"$PYTHON" scripts/generate_53_manifest.py --output /tmp/bgc-53-manifest.json

echo "[6/6] optional short training-entry smoke test (see README section below)"
cat <<'EOF'
Not launched automatically. The training entry is hydra-launcher based; do NOT
invoke src/train.py directly with torchrun. Use the project launcher, for example:

  SKIP_LATENTS=1 bash scripts/bgc/run_arm.sh \
    alphaflow-bgc-latentspace-B-2 1 3 \
    training.save_init=true training.freqs.snapshot=1

Success criteria: the launcher exits 0 and the experiment directory contains a
snapshot plus .manifest.json. Locate it under the configured experiments dir and
run:

  python scripts/verify_p0c_p0b_artifact.py --snapshot <snapshot.pt>

This is only an engineering smoke test, not a formal experiment.
EOF

echo "P0C_LINUX_VERIFY_DONE"
