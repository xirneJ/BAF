"""Compare two training snapshots produced by this repo.

Used as the engineering-equivalence gate for BGC: the `joint` arm applies the
original `g_D + g_I` gradient through the BGC accumulator and must match the
`original_total` arm (same seed / same steps / same hardware) up to floating
point re-association.

Exit code is 0 when the comparison passes, 1 otherwise, so it can be used in a
shell pipeline.

Usage:
    python scripts/bgc/compare_snapshots.py A.pt B.pt [--state net|ema|both]
        [--atol 1e-5] [--rtol 1e-4] [--top 10]
"""

from __future__ import annotations

import argparse
import math
import sys

import torch


def _load_snapshot(path: str) -> dict:
    snapshot = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(snapshot, dict):
        raise TypeError(f'Expected a dict snapshot at {path}, got {type(snapshot)}')
    return snapshot


def _as_float(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_floating_point():
        return tensor.float()
    return tensor.to(torch.float64)


def _compare_state_dicts(
    name: str,
    a: dict,
    b: dict,
    *,
    atol: float,
    rtol: float,
    top: int,
) -> dict:
    keys_a, keys_b = set(a.keys()), set(b.keys())
    missing = sorted(keys_a ^ keys_b)
    matched = sorted(keys_a & keys_b)

    total_numel = 0
    diff_sq = 0.0
    ref_sq = 0.0
    global_max_abs = 0.0
    worst: list[tuple[float, float, str]] = []  # (max_abs_diff, ref_max_abs, key)
    failures: list[str] = []

    for key in matched:
        ta, tb = a[key], b[key]
        if ta.shape != tb.shape:
            failures.append(f'{key}: shape mismatch {tuple(ta.shape)} vs {tuple(tb.shape)}')
            continue
        if ta.numel() == 0:
            continue
        fa, fb = _as_float(ta), _as_float(tb)
        if fa.dtype != fb.dtype:
            fa, fb = fa.double(), fb.double()
        diff = fa - fb
        max_abs = float(diff.abs().max())
        ref_max = float(fb.abs().max())
        tolerance = atol + rtol * ref_max
        if not math.isfinite(max_abs) or max_abs > tolerance:
            failures.append(f'{key}: max|diff|={max_abs:.3e} > tol={tolerance:.3e} (ref max={ref_max:.3e})')
        total_numel += fa.numel()
        diff_sq += float((diff.double() ** 2).sum())
        ref_sq += float((fb.double() ** 2).sum())
        global_max_abs = max(global_max_abs, max_abs)
        worst.append((max_abs, ref_max, key))

    worst.sort(reverse=True)
    rel_l2 = math.sqrt(diff_sq / ref_sq) if ref_sq > 0 else (0.0 if diff_sq == 0 else float('inf'))
    return {
        'state': name,
        'matched': len(matched),
        'missing_or_extra': missing,
        'numel': total_numel,
        'max_abs_diff': global_max_abs,
        'rel_l2_diff': rel_l2,
        'failures': failures,
        'worst': worst[:top],
    }


def _print_report(report: dict, atol: float, rtol: float) -> None:
    print(f"[{report['state']}] matched={report['matched']} numel={report['numel']:,}")
    if report['missing_or_extra']:
        print(f"[{report['state']}] missing/extra keys ({len(report['missing_or_extra'])}): "
              f"{report['missing_or_extra'][:10]}{' ...' if len(report['missing_or_extra']) > 10 else ''}")
    print(f"[{report['state']}] max|diff|={report['max_abs_diff']:.6e}  rel-L2 diff={report['rel_l2_diff']:.6e}")
    for max_abs, ref_max, key in report['worst']:
        print(f"[{report['state']}]   {key}: max|diff|={max_abs:.6e} ref-max={ref_max:.6e}")
    verdict = 'PASS' if not report['failures'] else 'FAIL'
    print(f"[{report['state']}] verdict={verdict} (atol={atol:g}, rtol={rtol:g})")
    for failure in report['failures'][:20]:
        print(f"[{report['state']}]   FAIL {failure}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('a', help='Reference snapshot (.pt)')
    parser.add_argument('b', help='Snapshot to compare against A (.pt)')
    parser.add_argument('--state', choices=['net', 'ema', 'both'], default='net')
    parser.add_argument('--atol', type=float, default=1e-5)
    parser.add_argument('--rtol', type=float, default=1e-4)
    parser.add_argument('--top', type=int, default=10)
    args = parser.parse_args(argv)

    snap_a, snap_b = _load_snapshot(args.a), _load_snapshot(args.b)

    print(f'A: {args.a}')
    print(f'B: {args.b}')
    stats_a = snap_a.get('stats')
    stats_b = snap_b.get('stats')
    if isinstance(stats_a, dict) and isinstance(stats_b, dict):
        for key in ('cur_step', 'cur_nimg'):
            if key in stats_a and key in stats_b:
                marker = 'OK' if stats_a[key] == stats_b[key] else 'DIFF'
                print(f'[{key}] A={stats_a[key]} B={stats_b[key]} {marker}')
        if stats_a.get('cur_step') != stats_b.get('cur_step'):
            print('WARNING: the two snapshots were taken at different training steps.')

    states = ['net', 'ema'] if args.state == 'both' else [args.state]
    all_ok = True
    for state in states:
        if state not in snap_a or state not in snap_b:
            print(f'[{state}] skipped: missing in {"A" if state not in snap_a else "B"}')
            continue
        if snap_a[state] is None or snap_b[state] is None:
            print(f'[{state}] skipped: empty state dict')
            continue
        report = _compare_state_dicts(state, snap_a[state], snap_b[state], atol=args.atol, rtol=args.rtol, top=args.top)
        _print_report(report, args.atol, args.rtol)
        all_ok = all_ok and not report['failures'] and not report['missing_or_extra']

    print('EQUIVALENCE', 'PASS' if all_ok else 'FAIL')
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
