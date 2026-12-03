#!/usr/bin/env python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Write the 53-config index manifest. Delta values remain explicit candidates."""
import argparse
import json

from src.experiment.config_matrix import (
    CANDIDATE_DELTA_VALUES,
    build_53_config_matrix,
    matrix_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--deltas", type=float, nargs=4, default=list(CANDIDATE_DELTA_VALUES))
    parser.add_argument("--n-pilot", type=int, default=None)
    parser.add_argument("--n-pre", type=int, default=None)
    parser.add_argument("--n-main", type=int, default=None)
    parser.add_argument("--n-post", type=int, default=None)
    args = parser.parse_args()
    configs = build_53_config_matrix(
        args.deltas,
        n_pilot=args.n_pilot,
        n_pre=args.n_pre,
        n_main=args.n_main,
        n_post=args.n_post,
    )
    payload = matrix_manifest(configs)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    print(f"WROTE_53_MANIFEST {args.output}")
    print("delta_values_are_candidates=true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
