#!/usr/bin/env python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Inspect a saved BGC checkpoint without mutating it."""
import argparse
import json

import torch

from src.training import resume_policy as rp


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True)
    args = parser.parse_args()
    snapshot, manifest = rp.read_checkpoint_file(args.snapshot, require_manifest=True)
    required = {"checkpoint_meta", "rng_states", "data_states", "stats"}
    missing = required - set(snapshot)
    if missing:
        print(f"CHECKPOINT_MISSING {sorted(missing)}")
        return 1
    meta = snapshot["checkpoint_meta"]
    print("CHECKPOINT_OK")
    print(json.dumps(meta, indent=2, sort_keys=True, default=str))
    print(json.dumps(manifest, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
