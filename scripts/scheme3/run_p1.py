#!/usr/bin/env python
"""Scheme-3 P1 entry: build and validate the eight run plans.

This command intentionally does NOT start AlphaFlow training yet.  It validates
the registry, compensation modules, seed isolation and checkpoint metadata so
the integration layer can be wired without changing the frozen math.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.experiment.scheme3.entry import list_run_plans
from src.experiment.scheme3.metadata import state_dict_hash


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--init-checkpoint-sha256", required=True)
    parser.add_argument("--init-checkpoint-cfg-hash", required=True)
    parser.add_argument("--layer-names", nargs="+", required=True)
    parser.add_argument("--layer-sizes", nargs="+", type=int, required=True)
    parser.add_argument("--init-state-npz", required=True)
    args = parser.parse_args()

    state = dict(torch.load(args.init_state_npz, map_location="cpu", weights_only=False))
    plans = list_run_plans(
        layer_names=args.layer_names,
        layer_sizes=args.layer_sizes,
        init_checkpoint_path=args.init_checkpoint,
        init_checkpoint_sha256=args.init_checkpoint_sha256,
        init_checkpoint_cfg_hash=args.init_checkpoint_cfg_hash,
        init_model_state=state,
        pending_parameters=("batch_gpu", "world_size", "num_accum_rounds"),
    )
    payload = {
        "scheme3_p1_version": "scheme3-p1-config-v1",
        "init_model_state_hash": state_dict_hash(state),
        "configs": [
            {
                "config_id": plan.config.config_id,
                "input_mode": plan.config.input_mode,
                "objective": plan.config.objective,
                "variant": plan.config.variant,
                "init_seed": plan.config.init_seed,
                "n_main": plan.config.n_main,
                "global_batch": plan.config.global_batch,
                "metadata_hash": plan.metadata.metadata_hash(),
            }
            for plan in plans
        ],
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(
        "SCHEME3_P1_PLAN_OK "
        f"plans={len(plans)} "
        f"init_state_hash={state_dict_hash(state)[:16]}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
