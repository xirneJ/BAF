#!/usr/bin/env python
"""Execute or dry-run the 53-config scheduler using an explicit command map.

The command map is a JSON object keyed by frozen config IDs. This script never
invents commands or experiment parameters; the user must supply the real
per-config launch commands after reviewing the frozen plan.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.experiment.launcher import ExperimentLauncher
from src.experiment.scheduler import BudgetPlan, ExperimentScheduler


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--command-map", required=True, help="JSON {config_id: command}")
    parser.add_argument("--state", required=True, help="Durable launcher state JSON")
    parser.add_argument("--n-pilot", type=int, required=True)
    parser.add_argument("--n-pre", type=int, required=True)
    parser.add_argument("--n-main", type=int, required=True)
    parser.add_argument("--n-post", type=int, required=True)
    parser.add_argument("--n-confirm", type=int, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    with open(args.command_map, encoding="utf-8") as handle:
        command_map = json.load(handle)
    scheduler = ExperimentScheduler(
        budget=BudgetPlan(
            n_pilot=args.n_pilot,
            n_pre=args.n_pre,
            n_main=args.n_main,
            n_post=args.n_post,
            n_confirm=args.n_confirm,
        )
    )
    launcher = ExperimentLauncher(
        scheduler, state_path=args.state, command_map=command_map
    )
    launcher.execute(dry_run=not args.execute)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
