"""Fixed-gradient trade-off table for BGC strategy selection.

For a synthetic pair of gradients with a prescribed cosine and norm ratio, print
what each compensation strategy does at that single gradient state:

- applied? and chosen (lambda_D, lambda_I),
- first-order progress on each objective: P_D = g_D·d_total, P_I = g_I·d_total,
  normalized by a=||g_D||^2 and b=||g_I||^2 (positive = descent),
- "oracle" = best possible min normalized progress over the feasible rectangle.

This shows *why* plain lower_bound can slow the dominant objective down at large
|cos|, and which strategy (gate / progress_guard) avoids that. It needs no data
or GPU; it is the theoretical counterpart of `analyze_gradient_tradeoff.py`.

Usage:
    python scripts/bgc/fixed_gradient_tradeoff.py
    python scripts/bgc/fixed_gradient_tradeoff.py --csv runs/bgc_synthetic/fixed_gradient_tradeoff.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.gradient_compensation import compute_gradient_statistics


def _gradients(a: float, b: float, cosine: float):
    """Build 2D gradients g_D=(sqrt(a),0), g_I=b^0.5*(cos, sin)."""
    import torch

    g_d = torch.tensor([math.sqrt(a), 0.0], dtype=torch.float64)
    g_i = torch.tensor(
        [math.sqrt(b) * cosine, math.sqrt(b) * math.sqrt(max(0.0, 1.0 - cosine * cosine))],
        dtype=torch.float64,
    )
    return g_d, g_i


def _progress(g_d, g_i, d_total) -> tuple[float, float]:
    a = float((g_d * g_d).sum())
    b = float((g_i * g_i).sum())
    return float((g_d * d_total).sum()) / a, float((g_i * d_total).sum()) / b


def _evaluate(strategy: str, cosine: float, norm_ratio: float, floor: float, gate: float | None):
    a, b = 1.0, 1.0 / (norm_ratio * norm_ratio)
    g_d, g_i = _gradients(a, b, cosine)

    stats = compute_gradient_statistics(
        [g_d], [g_i],
        strategy=strategy,  # type: ignore[arg-type]
        delta_d=0.1, delta_i=0.1,
        max_abs_cosine=gate,
        progress_floor=floor if floor > 0.0 else 0.5,  # unused by lower_bound
    )
    if stats.compensation_applied:
        lambda_d = float(stats.lambda_direction)
        lambda_i = float(stats.lambda_interval)
        d_total = (1.0 + lambda_i) * g_d + (1.0 + lambda_d) * g_i
        applied = True
    else:
        lambda_d = lambda_i = 0.0
        d_total = g_d + g_i
        applied = False

    p_d, p_i = _progress(g_d, g_i, d_total)
    return applied, lambda_d, lambda_i, p_d, p_i


def _oracle(cosine: float, norm_ratio: float) -> float:
    a, b = 1.0, 1.0 / (norm_ratio * norm_ratio)
    c = cosine * math.sqrt(a * b)
    if not (a > 0.0 and b > 0.0 and c < 0.0):
        return min((a + c) / a, (c + b) / b)
    lower_d, upper_d = -c / b, a / (-c)
    lower_i, upper_i = -c / a, b / (-c)
    epsilon = 1e-6
    d_lo, d_hi = lower_d + epsilon * (upper_d - lower_d), upper_d - epsilon * (upper_d - lower_d)
    i_lo, i_hi = lower_i + epsilon * (upper_i - lower_i), upper_i - epsilon * (upper_i - lower_i)
    if not (0.0 < d_lo < d_hi and 0.0 < i_lo < i_hi):
        return min((a + c) / a, (c + b) / b)
    best = -math.inf
    for lambda_d in (d_lo, d_hi):
        for lambda_i in (i_lo, i_hi):
            p_d = (a + c + lambda_i * a + lambda_d * c) / a
            p_i = (b + c + lambda_i * c + lambda_d * b) / b
            best = max(best, min(p_d, p_i))
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--csv', default=None, help='Optional CSV output path')
    args = parser.parse_args(argv)

    cosines = [0.2, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
    ratios = [1.0, 3.0, 10.0]
    variants = [
        ('lower_bound', 'lower_bound', None, 0.0),
        ('gate0.7', 'lower_bound', 0.7, 0.0),
        ('gate0.5', 'lower_bound', 0.5, 0.0),
        ('pg0.5', 'progress_guard', None, 0.5),
        ('pg0.2', 'progress_guard', None, 0.2),
    ]

    rows: list[dict] = []
    for ratio in ratios:
        for cosine in cosines:
            oracle = _oracle(-cosine, ratio)
            for name, strategy, gate, floor in variants:
                applied, lambda_d, lambda_i, p_d, p_i = _evaluate(strategy, -cosine, ratio, floor, gate)
                rows.append({
                    'norm_ratio': ratio,
                    'abs_cos': cosine,
                    'strategy': name,
                    'applied': int(applied),
                    'lambda_d': lambda_d,
                    'lambda_i': lambda_i,
                    'P_D/a': p_d,
                    'P_I/b': p_i,
                    'min_progress': min(p_d, p_i),
                    'oracle_min': oracle,
                })

    header = f'{"|gD|/|gI|":>9s} {"|cos|":>6s} {"strategy":>12s} {"applied":>7s} {"P_D/a":>8s} {"P_I/b":>8s} {"min":>8s} {"oracle":>8s}'
    print(header)
    last_ratio = None
    for row in rows:
        if row['norm_ratio'] != last_ratio:
            print('-' * len(header))
            last_ratio = row['norm_ratio']
        print(
            f'{row["norm_ratio"]:9.1f} {row["abs_cos"]:6.2f} {row["strategy"]:>12s} '
            f'{row["applied"]:7d} {row["P_D/a"]:8.3f} {row["P_I/b"]:8.3f} '
            f'{row["min_progress"]:8.3f} {row["oracle_min"]:8.3f}'
        )

    if args.csv:
        path = Path(args.csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f'saved: {path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
