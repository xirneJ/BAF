#!/usr/bin/env python
"""Run two real I1/I2 branch-start preflights, compare, and optionally continue.

The two commands must be the real training commands for one I1 and one I2 branch
with ``training.resume.resume_policy`` set.  The launcher sets
``BGC_BRANCH_PREFLIGHT`` so each process exits immediately after loading the
branch and writing its non-Adam state.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.training.branch_preflight import compare_branch_preflights


def _run(command: str, preflight_path: str) -> None:
    env = dict(os.environ)
    env["BGC_BRANCH_PREFLIGHT"] = preflight_path
    print(f"[preflight] {command}", flush=True)
    result = subprocess.run(command, shell=True, env=env)
    if result.returncode != 0:
        raise SystemExit(f"Branch preflight failed with exit code {result.returncode}.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--i1-cmd", required=True, help="Real I1 training command")
    parser.add_argument("--i2-cmd", required=True, help="Real I2 training command")
    parser.add_argument("--workdir", default=".")
    parser.add_argument("--preflight-dir", default="/tmp/bgc-branch-preflight")
    args = parser.parse_args()
    os.makedirs(args.preflight_dir, exist_ok=True)
    i1_path = os.path.join(args.preflight_dir, "i1.pt")
    i2_path = os.path.join(args.preflight_dir, "i2.pt")
    cwd = os.getcwd()
    try:
        os.chdir(args.workdir)
        _run(args.i1_cmd, i1_path)
        _run(args.i2_cmd, i2_path)
    finally:
        os.chdir(cwd)
    compare_branch_preflights(i1_path, i2_path)
    print("BRANCH_PREFLIGHT_OK")
    print("Both branches loaded from the same source and differ only in Adam history.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
