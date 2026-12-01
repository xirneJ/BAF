#!/usr/bin/env bash
# One-command project status report:
#   GPU / disk, experiment list, BGC mechanism metrics, offline gradient
#   trade-off analysis, and the collected FID table.
#
# Usage:
#   bash scripts/bgc/report_status.sh
#
# Safe to run at any time; read-only (it never trains or deletes anything).

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

echo "=== GPU ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv 2>/dev/null || echo "nvidia-smi unavailable"
echo
echo "=== DISK (home) ==="
df -h ~ | tail -2
echo
echo "=== EXPERIMENTS (newest first) ==="
ls -dt experiments/*/ 2>/dev/null | head -20
echo

for run in $(ls -d experiments/*bgc-delta-01*/ 2>/dev/null); do
    metrics="${run}output/metrics.jsonl"
    [ -f "$metrics" ] || continue
    echo "======================================================================"
    echo "BGC run: ${run}"
    echo "--- mechanism (last window) ---"
    python scripts/bgc/summarize_metrics.py \
        "$metrics" \
        --keys 'BGC_monitor|BGC_Adam/both_negative_rate|trajectory' 2>/dev/null | tail -24
    echo "--- offline gradient trade-off analysis ---"
    python scripts/bgc/analyze_gradient_tradeoff.py "$metrics" 2>/dev/null | tail -12
    echo
done

echo "=== FID RESULTS ==="
python scripts/bgc/collect_fid.py --root data --markdown 2>/dev/null | tail -40

echo
echo "=== HINT ==="
echo "Run the gated / progress_guard ablations when the GPU has >=6 GiB free:"
echo "  nohup bash scripts/bgc/run_ablation_arm.sh pg05 20000 \\"
echo "    loss.gradient_compensation.strategy=progress_guard \\"
echo "    loss.gradient_compensation.progress_floor=0.5 > data/logs/pg05.log 2>&1 &"
echo "  nohup bash scripts/bgc/run_gated_ablation.sh 0.7 0.5 > data/logs/gated_ablation.log 2>&1 &"
