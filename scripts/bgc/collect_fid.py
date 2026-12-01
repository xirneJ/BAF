"""Collect FID / FDD / FCD numbers from evaluation outputs.

Reads every `metrics.json` produced by `scripts/bgc/eval_arm.sh` (it also keeps a
copy under `data/results/`) and prints one row per (run, NFE, metric) so results
can be compared without re-reading the large generated-image folders.

Usage:
    python scripts/bgc/collect_fid.py [--root data] [--csv out.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path


def _iter_metric_files(root: Path):
    for pattern in ('**/metrics.json', 'results/*-metrics.json', '**/*-metrics.json'):
        for path in root.glob(pattern):
            if path.is_file():
                yield path


def _run_name(path: Path) -> str:
    if path.name == 'metrics.json':
        # <...>/<run>/output/metrics.json or <...>/<gen_dir>/metrics.json
        if path.parent.name == 'output':
            return path.parent.parent.name
        return path.parent.name
    # data/results/<tag>-<nfe>NFE-metrics.json
    return path.stem.replace('-metrics', '')


def _extract_rows(path: Path) -> list[dict]:
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except Exception as error:  # noqa: BLE001 - skip malformed files
        print(f'[skip] {path}: {error}', file=sys.stderr)
        return []

    rows: list[dict] = []
    if not isinstance(payload, dict):
        return rows

    for metric, result in payload.items():
        if not isinstance(result, dict):
            continue
        results = result.get('results')
        if not isinstance(results, dict):
            continue
        for name, value in results.items():
            if isinstance(value, (int, float)):
                rows.append({
                    'file': str(path),
                    'run': _run_name(path),
                    'metric': metric,
                    'name': name,
                    'value': float(value),
                })
    return rows


def _parse_nfe(run: str) -> int | None:
    match = re.search(r'(\d+)[-_]?NFE', run)
    return int(match.group(1)) if match else None


def _strip_nfe(run: str) -> str:
    return re.sub(r'[-_]?\d+[-_]?NFE', '', run).strip('-_')


def _print_markdown(rows: list[dict]) -> None:
    grouped: dict[tuple[str, str], dict[int | None, float]] = {}
    for row in rows:
        arm = _strip_nfe(row['run'])
        grouped.setdefault((arm, row['metric']), {})[_parse_nfe(row['run'])] = row['value']

    def fmt(value: float | None) -> str:
        return f'{value:.2f}' if isinstance(value, (int, float)) else ''

    print('| arm | metric | NFE1 | NFE2 |')
    print('|---|---|---:|---:|')
    for (arm, metric), values in sorted(grouped.items()):
        print(f'| {arm} | {metric} | {fmt(values.get(1))} | {fmt(values.get(2))} |')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', default='data', help='Directory containing generate/results outputs (default: data)')
    parser.add_argument('--csv', default=None, help='Optional CSV output path')
    parser.add_argument('--markdown', action='store_true', help='Print a pivoted markdown table instead of long rows')
    args = parser.parse_args(argv)

    root = Path(args.root)
    rows: list[dict] = []
    for path in sorted(set(_iter_metric_files(root))):
        rows.extend(_extract_rows(path))

    if not rows:
        print('No metrics found.')
        return 1

    rows.sort(key=lambda row: (row['run'], row['metric'], row['name']))
    if args.markdown:
        _print_markdown(rows)
    else:
        print(f'{"run":38s} {"metric":16s} {"name":28s} {"value":>12s}')
        for row in rows:
            print(f'{row["run"]:38s} {row["metric"]:16s} {row["name"]:28s} {row["value"]:12.4f}')

    if args.csv:
        with Path(args.csv).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['run', 'metric', 'name', 'value', 'file'])
            writer.writeheader()
            writer.writerows(rows)
        print(f'saved: {args.csv}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
