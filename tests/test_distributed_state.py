import pytest
import torch

from src.training import resume_policy as rp
from src.training.distributed_state import (
    DDP_STATE_VERSION,
    DistributedStateError,
    RankCheckpointState,
    capture_cuda_rng_state,
    collect_rank_states,
    deserialize_rank_states,
    restore_cuda_rng_state,
    restore_rank_state,
    serialize_rank_states,
    validate_world_size,
)


def _state(rank, seed):
    torch.manual_seed(seed)
    return RankCheckpointState(
        rank=rank,
        world_size=2,
        rng_state=rp.capture_rng_state(),
        attempt=3,
        microbatch=1,
        data_state={"supported": True, "source": "iterator", "state": {"position": 2}},
        cuda_rng_state=capture_cuda_rng_state(),
    )


def test_rank_states_serialize_and_restore_without_crossing():
    states = [_state(0, 10), _state(1, 20)]
    payload = serialize_rank_states(states)
    assert payload["version"] == DDP_STATE_VERSION
    restored = deserialize_rank_states(payload)
    assert [state.rank for state in restored] == [0, 1]
    assert not torch.equal(
        torch.as_tensor(restored[0].rng_state["torch_cpu"]),
        torch.as_tensor(restored[1].rng_state["torch_cpu"]),
    )

    torch.manual_seed(999)
    local = restore_rank_state(restored, rank=0, world_size=2)
    assert local.attempt == 3
    # rank 0 must use its own state; a rank-1 restore is separately testable.
    again = restore_rank_state(restored, rank=1, world_size=2)
    assert again.rank == 1


def test_world_size_mismatch_fails_closed():
    states = [_state(0, 0), _state(1, 1)]
    with pytest.raises(DistributedStateError):
        restore_rank_state(states, rank=0, world_size=4)
    validate_world_size(2, 2)
    with pytest.raises(DistributedStateError):
        validate_world_size(2, 4)
    with pytest.raises(DistributedStateError):
        restore_rank_state(
            [RankCheckpointState(rank=1, world_size=2, rng_state=states[0].rng_state, attempt=0, microbatch=0)],
            rank=0,
            world_size=2,
        )


def test_single_rank_collection_and_cuda_absence_policy():
    states = collect_rank_states(
        rank=0, world_size=1, attempt=1, microbatch=0, data_state=None
    )
    assert len(states) == 1
    assert states[0].rank == 0
    cuda_state = capture_cuda_rng_state()
    assert (cuda_state is None) == (not torch.cuda.is_available())
    restore_cuda_rng_state(cuda_state)
    # A CUDA state on a CPU-only runtime must fail closed.
    if not torch.cuda.is_available():
        with pytest.raises(DistributedStateError):
            restore_cuda_rng_state([torch.zeros(4, dtype=torch.uint8)])


def test_cuda_rng_restore_checks_device_count_with_mocked_cuda(monkeypatch):
    states = [torch.zeros(4, dtype=torch.uint8), torch.ones(4, dtype=torch.uint8)]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    applied = {}

    def _set(states_to_set):
        applied["states"] = states_to_set

    monkeypatch.setattr(torch.cuda, "set_rng_state_all", _set)
    restore_cuda_rng_state(states)
    assert len(applied["states"]) == 2

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(DistributedStateError):
        restore_cuda_rng_state(states)
