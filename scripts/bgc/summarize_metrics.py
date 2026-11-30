"""Summarize the local `metrics.jsonl` files produced by src/train.py.

The training loop writes one JSON line per logging step to
`<experiment_dir>/output/metrics.jsonl`, including the BGC diagnostics when BGC
is enabled (`Loss/train_BGC/*`, `Loss/train_BGC_monitor/*`,
`Loss/train_BGC_Adam/*`, `Loss/train_BGC_StepLoss/*`).

Usage:
    python scripts/bgc/summarize_metrics.py RUN1/metrics.jsonl [RUN2/metrics.jsonl ...]
        [--keys REGEX] [--tail N] [--compare] [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path


def _load(path: Path) -> list[dict]:
    records = []
    with path.open('r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print(f'WARNING: skipping malformed line in {path}', file=sys.stderr)
    records.sort(key=lambda r: r.get('step', 0))
    return records


def _scalar_keys(records: list[dict]) -> list[str]:
    keys = set()
    for record in records:
        for key, value in record.items():
            if key in ('step', 'nimg', 'wall_time'):
                continue
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                keys.add(key)
    return sorted(keys)


def _select(keys: list[str], pattern: str | None) -> list[str]:
    if pattern is None:
        return keys
    regex = re.compile(pattern)
    return [key for key in keys if regex.search(key)]


def _summarize(path: Path, records: list[dict], keys: list[str], tail: int) -> None:
    print('=' * 100)
    print(f'{path}  ({len(records)} records, step {records[0].get("step")}..{records[-1].get("step")})' if records else f'{path}  (empty)')
    if not records:
        return
    print(f'{"key":55s} {"count":>7s} {"first":>12s} {"last":>12s} {"min":>12s} {"max":>12s} {"mean":>12s}')
    for key in keys:
        values = [float(record[key]) for record in records if key in record and isinstance(record[key], (int, float))]
        values = [v for v in values if math.isfinite(v)]
        if not values:
            continue
        print(
            f'{key:55s} {len(values):7d} {values[0]:12.5g} {values[-1]:12.5g} '
            f'{min(values):12.5g} {max(values):12.5g} {sum(values) / len(values):12.5g}'
        )
    if tail > 0:
        print(f'--- last {tail} records ---')
        for record in records[-tail:]:
            payload = {k: v for k, v in record.items() if k in keys}
            print(f'step {record.get("step"):>7}: {json.dumps(payload, sort_keys=True)}')


def _compare(paths: list[Path], records_per_file: list[list[dict]], keys: list[str]) -> None:
    if len(paths) < 2:
        print('--compare needs at least two files', file=sys.stderr)
        return
    reference = {record['step']: record for record in records_per_file[0] if 'step' in record}
    print('=' * 100)
    print(f'COMPARE against {paths[0]} (matched by step)')
    for path, records in zip(paths[1:], records_per_file[1:]):
        lookup = {record['step']: record for record in records if 'step' in record}
        common_steps = sorted(set(reference) & set(lookup))
        print(f'--- {path}  ({len(common_steps)} common steps) ---')
        for key in keys:
            diffs = []
            for step in common_steps:
                a, b = reference[step].get(key), lookup[step].get(key)
                if isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isfinite(float(a)) and math.isfinite(float(b)):
                    diffs.append(float(b) - float(a))
            if not diffs:
                continue
            mean_abs = sum(abs(d) for d in diffs) / len(diffs)
            max_abs = max(abs(d) for d in diffs)
            print(f'{key:55s} n={len(diffs):5d} mean|d|={mean_abs:12.5g} max|d|={max_abs:12.5g}')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('files', nargs='+', type=Path)
    parser.add_argument('--keys', default='BGC', help='Regex over metric names (use ".*" for all).')
    parser.add_argument('--tail', type=int, default=0, help='Also print the last N records.')
    parser.add_argument('--compare', action='store_true', help='Compare every file against the first one.')
    parser.add_argument('--json', action='store_true', help='Emit machine-readable summaries too.')
    args = parser.parse_args(argv)

    records_per_file = [_load(path) for path in args.files]
    keys: list[str] = []
    for records in records_per_file:
        keys = sorted(set(keys) | set(_select(_scalar_keys(records), args.keys)))

    for path, records in zip(args.files, records_per_file):
        _summarize(path, records, keys, args.tail)

    if args.compare and len(args.files) > 1:
        _compare(args.files, records_per_file, keys)

    if args.json:
        payload = []
        for path, records in zip(args.files, records_per_file):
            summary = {}
            for key in keys:
                values = [float(r[key]) for r in records if key in r and isinstance(r[key], (int, float)) and math.isfinite(float(r[key]))]
                if values:
                    summary[key] = {
                        'count': len(values),
                        'first': values[0],
                        'last': values[-1],
                        'min': min(values),
                        'max': max(values),
                        'mean': sum(values) / len(values),
                    }
            payload.append({'file': str(path), 'summary': summary})
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
