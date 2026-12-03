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

echo "[4/6] DDP/NCCL rank-local RNG (requires ndevices >= RANKS)"
NPROC="$RANKS" "$PYTHON" -m torch.distributed.run \
  --standalone --nproc_per_node="$RANKS" scripts/verify_p0c_ddp_rng.py --backend nccl

echo "[5/6] 53-config manifest (delta candidates remain explicit)"
"$PYTHON" scripts/generate_53_manifest.py --output /tmp/bgc-53-manifest.json

echo "[6/6] optional short training-entry smoke test (see README section below)"
cat <<'EOF'
Not launched automatically. On the server, after reviewing configs, run a short
engineering smoke test with your own experiment config/data paths, for example:

  torchrun --standalone --nproc_per_node=2 src/train.py \
    +experiment=alphaflow-bgc-latentspace-B-2 \
    training.max_steps=3 training.freqs.snapshot=1 training.save_init=true \
    output_dir=/tmp/bgc-smoke

Success criteria: process exits 0, snapshot and .manifest.json are written,
`python scripts/verify_p0c_p0b_artifact.py --snapshot /tmp/bgc-smoke/snapshot-00000003.pt`
prints CHECKPOINT_OK. Do not use this smoke test as a formal experiment.
EOF

echo "P0C_LINUX_VERIFY_DONE"
