"""Offline analysis of the BGC gradient trade-off from a training metrics.jsonl.

The BGC run logs `Loss/train_BGC/gd_norm`, `gi_norm` and `gd_dot_gi` every
logging step. From those we can reconstruct a = ||g_D||^2, b = ||g_I||^2,
c = g_D·g_I and simulate, *at the recorded parameter states*, what each
compensation strategy would have produced:

- lower_bound: lambda_D/I from the lower-bound rule (fallback when infeasible);
- gate:        lower_bound only when |cos| < threshold, else original g_D+g_I;
- progress_guard: only when some lambda keeps both objectives above a progress floor;
- oracle:      best possible min normalized progress over the feasible rectangle
               (upper bound for any lambda choice, used as a diagnostic).

This does not replace training: it tells whether a variant can in principle
avoid the "sacrifice the dominant objective" problem seen with plain
lower_bound, before spending GPU hours.

Usage:
    python scripts/bgc/analyze_gradient_tradeoff.py RUN/metrics.jsonl [more.jsonl ...]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_records(path: Path) -> list[dict]:
    records = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if all(key in payload for key in ('Loss/train_BGC/gd_norm', 'Loss/train_BGC/gi_norm', 'Loss/train_BGC/gd_dot_gi')):
                records.append(payload)
    return records


def _progress(a: float, b: float, c: float, lambda_d: float, lambda_i: float) -> tuple[float, float]:
    # d_total = (1+lambda_I) g_D + (1+lambda_D) g_I
    return (
        a + c + lambda_i * a + lambda_d * c,
        b + c + lambda_i * c + lambda_d * b,
    )


def _lower_bound_coefficients(a: float, b: float, c: float, delta: float) -> tuple[float, float] | None:
    if not (a > 0.0 and b > 0.0 and c < 0.0):
        return None
    lower_d, upper_d = -c / b, a / (-c)
    lower_i, upper_i = -c / a, b / (-c)
    lambda_d = lower_d * (1.0 + delta)
    lambda_i = lower_i * (1.0 + delta)
    if lower_d < lambda_d < upper_d and lower_i < lambda_i < upper_i:
        return lambda_d, lambda_i
    return None


def _progress_guard_coefficients(a: float, b: float, c: float, delta: float, floor: float) -> tuple[float, float] | None:
    import torch

    from src.training.gradient_compensation import _progress_guard_coefficients as impl

    selected = impl(
        torch.tensor(a, dtype=torch.float64),
        torch.tensor(b, dtype=torch.float64),
        torch.tensor(c, dtype=torch.float64),
        delta_d=delta,
        delta_i=delta,
        progress_floor=floor,
    )
    return selected


def _oracle_max_min_progress(a: float, b: float, c: float, delta: float) -> float:
    """Best possible min(P_D/a, P_I/b) over the full feasible rectangle.

    Uses a tiny epsilon instead of `delta` so the oracle is a true upper bound
    (it also covers the interior point used by the lower-bound rule).
    """
    epsilon = 1e-6
    if not (a > 0.0 and b > 0.0 and c < 0.0):
        return min((a + c) / a, (c + b) / b)
    lower_d, upper_d = -c / b, a / (-c)
    lower_i, upper_i = -c / a, b / (-c)
    span_d, span_i = upper_d - lower_d, upper_i - lower_i
    d_lo, d_hi = lower_d + epsilon * span_d, upper_d - epsilon * span_d
    i_lo, i_hi = lower_i + epsilon * span_i, upper_i - epsilon * span_i
    if not (0.0 < d_lo < d_hi and 0.0 < i_lo < i_hi):
        return min((a + c) / a, (c + b) / b)
    candidates = [(d_lo, i_lo), (d_lo, i_hi), (d_hi, i_lo), (d_hi, i_hi)]
    if abs(b - c) > 1e-300:
        for lambda_i in (i_lo, i_hi):
            lambda_d = ((a - c) * lambda_i - (b - a)) / (b - c)
            if d_lo < lambda_d < d_hi:
                candidates.append((lambda_d, lambda_i))
    if abs(a - c) > 1e-300:
        for lambda_d in (d_lo, d_hi):
            lambda_i = ((b - a) + (b - c) * lambda_d) / (a - c)
            if i_lo < lambda_i < i_hi:
                candidates.append((lambda_d, lambda_i))
    best = -math.inf
    for lambda_d, lambda_i in candidates:
        p_d, p_i = _progress(a, b, c, lambda_d, lambda_i)
        best = max(best, min(p_d / a, p_i / b))
    return best


def _simulate(records: list[dict], *, strategy: str, delta: float, gate: float | None, floor: float) -> dict:
    stats = {
        'n': 0,
        'applied': 0,
        'fallback': 0,
        'progress_direction': [],
        'progress_interval': [],
        'min_progress': [],
        'oracle_min_progress': [],
        'cosines': [],
    }
    for record in records:
        gd = float(record['Loss/train_BGC/gd_norm'])
        gi = float(record['Loss/train_BGC/gi_norm'])
        dot = float(record['Loss/train_BGC/gd_dot_gi'])
        a, b, c = gd * gd, gi * gi, dot
        if a <= 0.0 or b <= 0.0:
            continue
        norm_product = math.sqrt(a * b)
        cosine = max(-1.0, min(1.0, c / norm_product))
        stats['n'] += 1
        stats['cosines'].append(cosine)
        stats['oracle_min_progress'].append(_oracle_max_min_progress(a, b, c, delta))

        selected = None
        gated_out = gate is not None and abs(cosine) >= gate
        if c < 0.0 and not gated_out:
            if strategy == 'progress_guard':
                selected = _progress_guard_coefficients(a, b, c, delta, floor)
            else:
                selected = _lower_bound_coefficients(a, b, c, delta)

        if selected is None:
            stats['fallback'] += 1
            p_d, p_i = _progress(a, b, c, 0.0, 0.0)  # original g_D + g_I
        else:
            stats['applied'] += 1
            p_d, p_i = _progress(a, b, c, selected[0], selected[1])
        stats['progress_direction'].append(p_d / a)
        stats['progress_interval'].append(p_i / b)
        stats['min_progress'].append(min(p_d / a, p_i / b))
    return stats


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float('nan')


def _print_table(path: Path, records: list[dict], delta: float) -> None:
    print('=' * 118)
    print(f'{path}  ({len(records)} steps with BGC statistics)')
    if not records:
        return
    variants = [
        ('lower_bound', {'strategy': 'lower_bound', 'gate': None, 'floor': 0.0}),
        ('gate_0.7', {'strategy': 'lower_bound', 'gate': 0.7, 'floor': 0.0}),
        ('gate_0.5', {'strategy': 'lower_bound', 'gate': 0.5, 'floor': 0.0}),
        ('progress_guard_0.5', {'strategy': 'progress_guard', 'gate': None, 'floor': 0.5}),
        ('progress_guard_0.7', {'strategy': 'progress_guard', 'gate': None, 'floor': 0.7}),
    ]
    print(f'{"variant":22s} {"applied":>8s} {"P_D/a":>8s} {"P_I/b":>8s} {"min":>8s} '
          f'{"oracle":>8s} {"mean|cos|":>9s}')
    for name, kwargs in variants:
        stats = _simulate(records, delta=delta, **kwargs)
        if stats['n'] == 0:
            continue
        applied_frac = stats['applied'] / stats['n']
        print(f'{name:22s} {applied_frac:8.3f} {_mean(stats["progress_direction"]):8.3f} '
              f'{_mean(stats["progress_interval"]):8.3f} {_mean(stats["min_progress"]):8.3f} '
              f'{_mean(stats["oracle_min_progress"]):8.3f} {_mean([abs(x) for x in stats["cosines"]]):9.3f}')
    print('说明：P_D/a、P_I/b 是更新方向在 g_D、g_I 上的一阶下降（按各自范数平方归一化，>0 表示下降）；')
    print('      min 是两者较小值（同时下降的“瓶颈”）；oracle 是当前梯度下任何 λ 能达到的最好 min（诊断上界）。')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('metrics', nargs='+', type=Path, help='metrics.jsonl from BGC-enabled runs')
    parser.add_argument('--delta', type=float, default=0.1, help='lower-bound interior fraction (default 0.1)')
    args = parser.parse_args(argv)

    for path in args.metrics:
        records = _load_records(path)
        _print_table(path, records, args.delta)
    return 0


if __name__ == '__main__':
    sys.exit(main())
