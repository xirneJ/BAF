#!/usr/bin/env python
"""Dry-run the 53-config BGC experiment scheduler. Does not launch training."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.experiment.config_matrix import CANDIDATE_DELTA_VALUES, build_53_config_matrix
from src.experiment.scheduler import BudgetPlan, ExperimentScheduler


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deltas", type=float, nargs=4, default=list(CANDIDATE_DELTA_VALUES))
    parser.add_argument("--n-pilot", type=int, required=True)
    parser.add_argument("--n-pre", type=int, required=True)
    parser.add_argument("--n-main", type=int, required=True)
    parser.add_argument("--n-post", type=int, required=True)
    parser.add_argument("--n-confirm", type=int, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    budget = BudgetPlan(
        n_pilot=args.n_pilot,
        n_pre=args.n_pre,
        n_main=args.n_main,
        n_post=args.n_post,
        n_confirm=args.n_confirm,
    )
    scheduler = ExperimentScheduler(budget=budget, delta_values=args.deltas)
    if args.json:
        print(scheduler.to_json())
    else:
        plan = scheduler.dry_run()
        print(f"unique_configs={plan['unique_config_count']}")
        print(json.dumps(plan["counts"], sort_keys=True))
        print("P1/P2/P3/P4 dry-run only; no experiments launched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
