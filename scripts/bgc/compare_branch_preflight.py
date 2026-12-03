#!/usr/bin/env python
"""Compare real I1/I2 branch-start preflight payloads."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.training.branch_preflight import compare_branch_preflights


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--i1", required=True)
    parser.add_argument("--i2", required=True)
    args = parser.parse_args()
    compare_branch_preflights(args.i1, args.i2)
    print("BRANCH_PREFLIGHT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
