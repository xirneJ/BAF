#!/usr/bin/env python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""DDP/NCCL rank-local RNG and checkpoint-state check.

Launch with torchrun, for example:
  torchrun --nproc_per_node=2 scripts/verify_p0c_ddp_rng.py --backend nccl
"""
import argparse
import os

import torch
import torch.distributed as dist

from src.experiment.rng_protocol import IndependentRNGProtocol
from src.training import resume_policy as rp
from src.training.distributed_state import (
    collect_rank_states,
    deserialize_rank_states,
    restore_rank_state,
    serialize_rank_states,
    validate_world_size,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="nccl", choices=("nccl", "gloo"))
    args = parser.parse_args()
    if args.backend == "nccl" and not torch.cuda.is_available():
        raise SystemExit("NCCL requested but CUDA is unavailable.")
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank % torch.cuda.device_count())
    dist.init_process_group(backend=args.backend)
    if args.backend == "nccl" and torch.cuda.device_count() < dist.get_world_size():
        raise SystemExit(
            "NCCL requires at least one visible GPU per rank; "
            f"GPUs={torch.cuda.device_count()}, ranks={dist.get_world_size()}."
        )
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.manual_seed(1000 + rank)

    states = collect_rank_states(
        rank=rank,
        world_size=world_size,
        attempt=3,
        microbatch=1,
    )
    assert len(states) == world_size, (len(states), world_size)
    validate_world_size(world_size, world_size)
    payload = serialize_rank_states(states)
    deserialized = deserialize_rank_states(payload)
    assert [state.rank for state in deserialized] == list(range(world_size))

    # Re-derive the local stream after collecting all rank states.
    protocol = IndependentRNGProtocol(seed=123, rank=rank, attempt=3, microbatch=1)
    local = protocol.draw("noise", (16,))
    restored = restore_rank_state(states, rank=rank, world_size=world_size)
    assert restored.rank == rank
    protocol2 = IndependentRNGProtocol(seed=123, rank=rank, attempt=3, microbatch=1)
    # The protocol uses its own generators; this asserts rank isolation of the
    # captured global state by comparing the restored global RNG stream.
    expected_global = torch.rand(16)
    rp.restore_rng_state(restored.rng_state)
    actual_global = torch.rand(16)
    if not torch.equal(expected_global, actual_global):
        raise SystemExit(f"rank {rank}: restored global RNG stream mismatch")
    if torch.equal(local, protocol2.draw("noise", (16,))) is False:
        raise SystemExit(f"rank {rank}: independent RNG protocol mismatch")
    print(f"DDP_RNG_OK rank={rank}/{world_size} backend={args.backend}")
    dist.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
