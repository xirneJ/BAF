"""Lightweight CUDA validation for the five-stream RNG checkpoint protocol.

Run on Linux with:
    torchrun --standalone --nproc-per-node=1 scripts/bgc/validate_rng_gpu.py
    torchrun --standalone --nproc-per-node=2 scripts/bgc/validate_rng_gpu.py

This does not train a model and does not consume samples from the real data.
"""
import os
import tempfile

import torch
import torch.distributed as dist

from src.experiment.rng_protocol import (
    IndependentRNGProtocol,
    RNG_STREAMS,
    aggregate_rank_states,
)
from src.training.resume_policy import collect_rank_rng_protocol_states


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("cuda")

    protocol = IndependentRNGProtocol(
        seed=123, rank=rank, attempt=7, microbatch=2, device=device
    )
    protocol.draw("noise", (5,), device=device)
    local_state = protocol.state_dict()
    expected = {
        stream: protocol.draw(stream, (8,), device=device).detach().cpu()
        for stream in RNG_STREAMS
    }
    aggregate = collect_rank_rng_protocol_states(local_state)
    assert aggregate is not None
    assert aggregate["world_size"] == world_size
    selected = aggregate["states_by_rank"][rank]
    assert selected["rank"] == rank
    assert selected["attempt"] == local_state["attempt"]
    assert selected["microbatch"] == local_state["microbatch"]
    for stream in RNG_STREAMS:
        assert selected["stream_states"][stream].shape == local_state["stream_states"][stream].shape
    assert aggregate["generator_device"] == "cuda"

    # Simulate the checkpoint round-trip before constructing the restored
    # protocol.  train.py uses the aggregate-level device for construction.
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as handle:
        torch.save(aggregate, handle.name)
        saved_path = handle.name
    restored_aggregate = torch.load(saved_path, map_location="cpu", weights_only=False)
    os.unlink(saved_path)

    restored = IndependentRNGProtocol(
        seed=123,
        rank=rank,
        attempt=7,
        microbatch=2,
        device=torch.device(restored_aggregate["generator_device"]),
    )
    restored.load_state_dict(restored_aggregate)
    actual = {
        stream: restored.draw(stream, (8,), device=device).detach().cpu()
        for stream in RNG_STREAMS
    }
    for stream in RNG_STREAMS:
        assert torch.equal(actual[stream], expected[stream]), (
            f"rank {rank} stream {stream} is not continuous"
        )

    # rank0/rank1 must not receive the same stream state.
    local_digest = {
        stream: int(torch.tensor(restored_aggregate["states_by_rank"][rank]["stream_states"][stream]).sum())
        for stream in RNG_STREAMS
    }
    digests = [None] * world_size
    dist.all_gather_object(digests, local_digest)
    if world_size == 2:
        assert digests[0] != digests[1], "rank0 and rank1 received identical RNG state"

    # A mismatched world size must fail explicitly.
    bad = dict(restored_aggregate)
    bad["world_size"] = world_size + 1
    try:
        IndependentRNGProtocol(
            seed=123,
            rank=rank,
            attempt=7,
            microbatch=2,
            device=torch.device(bad["generator_device"]),
        ).load_state_dict(bad)
    except Exception as error:
        if "world_size" not in str(error):
            raise
    else:
        raise AssertionError("world_size mismatch was not rejected")

    print(f"RNG_GPU_CHECK_OK rank={rank} world_size={world_size}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
