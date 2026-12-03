"""Branch-start preflight capture for real I1/I2 training launches.

The training process can run with ``BGC_BRANCH_PREFLIGHT`` set; it loads the
selected branch, writes a branch-start payload, and exits *before* any optimizer
step.  A separate comparison command asserts that the I1/I2 payloads differ
only in Adam history (which is intentionally reset/restored).
"""

from __future__ import annotations

import os
from dataclasses import asdict
from typing import Any

import torch

from src.training import resume_policy as checkpoint_utils
from src.utils import misc


def _comparable_stats(stats: Any) -> dict[str, Any]:
    payload = asdict(stats) if not isinstance(stats, dict) else dict(stats)
    # Wall-clock start time is not branch-relevant state.
    payload.pop("start_time", None)
    return payload


def capture_branch_preflight(
    path: str,
    *,
    nets,
    optimizers,
    data,
    stats,
    source_checkpoint_id: str | None,
    source_checkpoint_sha256: str | None,
) -> dict[str, Any]:
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    net = misc.unwrap_module(nets.net)
    ema = misc.unwrap_module(nets.ema) if nets.ema is not None else None
    payload = {
        "rank": rank,
        "net": net.state_dict(),
        "ema": ema.state_dict() if ema is not None else None,
        "lr_scheduler": (
            optimizers.lr_scheduler.state_dict()
            if optimizers.lr_scheduler is not None
            else None
        ),
        "grad_scaler": (
            optimizers.grad_scaler.state_dict()
            if optimizers.grad_scaler is not None
            else None
        ),
        "stats": _comparable_stats(stats),
        "data_state": checkpoint_utils.capture_data_state(data),
        "data_states": checkpoint_utils.collect_rank_data_states(data),
        "rng_states": checkpoint_utils.collect_rank_rng_states(),
        "optimizer": {
            "type": type(optimizers.optimizer).__name__,
            "param_groups": optimizers.optimizer.state_dict()["param_groups"],
        },
        "source_checkpoint_id": source_checkpoint_id,
        "source_checkpoint_sha256": source_checkpoint_sha256,
    }
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return payload


def compare_branch_preflights(
    i1_path: str,
    i2_path: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    i1 = torch.load(i1_path, map_location="cpu", weights_only=False)
    i2 = torch.load(i2_path, map_location="cpu", weights_only=False)
    # Backward compatibility for preflight files written before start_time was
    # excluded. Wall-clock start time is not a branch-state coordinate.
    for payload in (i1, i2):
        if isinstance(payload.get("stats"), dict):
            payload["stats"].pop("start_time", None)
    for label, payload in (("i1", i1), ("i2", i2)):
        source_id = payload.get("source_checkpoint_id")
        source_sha = payload.get("source_checkpoint_sha256")
        if not source_id or not source_sha:
            raise checkpoint_utils.ResumePolicyError(
                f"{label} preflight is missing source checkpoint ID/SHA256."
            )
    if i1["source_checkpoint_id"] != i2["source_checkpoint_id"]:
        raise checkpoint_utils.ResumePolicyError(
            "I1/I2 preflight source checkpoint IDs differ."
        )
    if i1["source_checkpoint_sha256"] != i2["source_checkpoint_sha256"]:
        raise checkpoint_utils.ResumePolicyError(
            "I1/I2 preflight source checkpoint hashes differ."
        )
    checkpoint_utils.assert_non_adam_state_equal(i1, i2)
    return i1, i2
