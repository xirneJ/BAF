"""Rank-local checkpoint state and CUDA RNG helpers for BGC P0-C.

No real NCCL/CUDA validation is claimed by CPU tests.  The CPU path exercises
rank isolation and world-size checks through injectable distributed primitives.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable

import torch

from src.training import resume_policy as checkpoint_utils

DDP_STATE_VERSION = "bgc-ddp-state-v1"
CUDA_RNG_VERSION = "bgc-cuda-rng-v1"


class DistributedStateError(RuntimeError):
    pass


@dataclass
class RankCheckpointState:
    rank: int
    world_size: int
    rng_state: dict[str, Any]
    attempt: int
    microbatch: int
    data_state: dict[str, Any] | None = None
    cuda_rng_state: list[torch.Tensor] | None = None
    version: str = DDP_STATE_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _dist_initialized() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def capture_cuda_rng_state() -> list[torch.Tensor] | None:
    if not torch.cuda.is_available():
        return None
    states = torch.cuda.get_rng_state_all()
    return [state.detach().cpu().clone() for state in states]


def restore_cuda_rng_state(
    states: list[torch.Tensor] | None,
    *,
    require_if_cuda_available: bool = True,
) -> None:
    if not torch.cuda.is_available():
        if states:
            raise DistributedStateError(
                "Checkpoint contains CUDA RNG state but CUDA is not available."
            )
        return
    if states is None:
        if require_if_cuda_available:
            raise DistributedStateError(
                "CUDA is available but the checkpoint has no CUDA RNG state."
            )
        return
    if len(states) != torch.cuda.device_count():
        raise DistributedStateError(
            "CUDA RNG device count mismatch: "
            f"checkpoint={len(states)}, runtime={torch.cuda.device_count()}."
        )
    torch.cuda.set_rng_state_all([state.cpu() for state in states])


def validate_world_size(
    checkpoint_world_size: int, current_world_size: int, *, strict: bool = True
) -> None:
    if checkpoint_world_size < 1 or current_world_size < 1:
        raise DistributedStateError("world_size must be >= 1.")
    if strict and checkpoint_world_size != current_world_size:
        raise DistributedStateError(
            "Checkpoint world_size mismatch: "
            f"checkpoint={checkpoint_world_size}, current={current_world_size}."
        )


def collect_rank_states(
    *,
    rank: int,
    world_size: int,
    attempt: int,
    microbatch: int,
    data_state: dict[str, Any] | None = None,
    gather: Callable[[list[RankCheckpointState], RankCheckpointState], list[RankCheckpointState]]
    | None = None,
) -> list[RankCheckpointState]:
    local = RankCheckpointState(
        rank=rank,
        world_size=world_size,
        rng_state=checkpoint_utils.capture_rng_state(),
        attempt=int(attempt),
        microbatch=int(microbatch),
        data_state=data_state,
        cuda_rng_state=capture_cuda_rng_state(),
    )
    if world_size <= 1:
        return [local]
    if gather is not None:
        return gather([], local)
    if not _dist_initialized():
        raise DistributedStateError(
            "world_size > 1 requires an initialized torch.distributed process group."
        )
    gathered: list[RankCheckpointState | None] = [None] * world_size
    torch.distributed.all_gather_object(gathered, local)
    return [item for item in gathered if item is not None]


def restore_rank_state(
    states: Iterable[RankCheckpointState],
    *,
    rank: int,
    world_size: int,
    data: Any = None,
    restore_data: bool = False,
) -> RankCheckpointState:
    states = list(states)
    validate_world_size(len(states), world_size)
    if rank < 0 or rank >= len(states):
        raise DistributedStateError(f"No checkpoint state for rank {rank}.")
    local = states[rank]
    if local.rank != rank:
        raise DistributedStateError(
            f"Rank state ordering mismatch: slot {rank} contains rank {local.rank}."
        )
    checkpoint_utils.restore_rng_state(local.rng_state)
    restore_cuda_rng_state(local.cuda_rng_state)
    if restore_data and data is not None and local.data_state is not None:
        checkpoint_utils.restore_data_state(data, local.data_state, required=True)
    return local


def serialize_rank_states(states: Iterable[RankCheckpointState]) -> dict[str, Any]:
    states = list(states)
    return {
        "version": DDP_STATE_VERSION,
        "world_size": len(states),
        "ranks": [state.to_dict() for state in states],
    }


def deserialize_rank_states(payload: dict[str, Any]) -> list[RankCheckpointState]:
    if payload.get("version") != DDP_STATE_VERSION:
        raise DistributedStateError(
            f"Unsupported DDP state version: {payload.get('version')!r}."
        )
    states = [RankCheckpointState(**item) for item in payload["ranks"]]
    if len(states) != int(payload["world_size"]):
        raise DistributedStateError("DDP state rank count does not match world_size.")
    return states
