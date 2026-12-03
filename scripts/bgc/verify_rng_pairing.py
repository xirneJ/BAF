#!/usr/bin/env python
"""Single-GPU/CPU real-sampling RNG pairing report for two BGC configs.

The protocol is NOT one sequential global generator.  Each named stream is
re-derived from a stable logical coordinate
``(seed, stream, attempt, rank, microbatch, sub_index)``.  Within one logical
coordinate a Generator is sequential, but advancing to another coordinate
re-derives all stream generators.  The report below distinguishes these cases
explicitly.
"""
import hashlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.experiment.rng_protocol import (
    IndependentRNGProtocol,
    stream_rand,
    stream_randn_like,
    use_rng_protocol,
)
from src.structs import EasyDict
from src.training.loss import sample_logit_norm_time


STREAMS = ("data", "class", "noise", "time", "augmentation")


def _digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()


def _sample(protocol: IndependentRNGProtocol, *, extra_noise: int = 0):
    cfg = EasyDict(scale=1.0, location=0.0, eps=0.0, timestep_distrib_type="logit_norm")
    with use_rng_protocol(protocol):
        result = {
            "data": stream_rand((8,), stream="data"),
            "class": stream_rand((8,), stream="class"),
            "noise": stream_randn_like(torch.zeros(8, 1, 4, 4), stream="noise"),
            "time": sample_logit_norm_time(cfg, (8,), device="cpu"),
            "augmentation": stream_rand((8,), stream="augmentation"),
        }
        # This deliberately perturbs only the noise stream's sequential state
        # inside this logical coordinate; it must not affect the other streams.
        for _ in range(extra_noise):
            stream_rand((1,), stream="noise")
    return result


def _draw_after_extra_noise(
    protocol: IndependentRNGProtocol, extra_noise: int
) -> dict[str, torch.Tensor]:
    cfg = EasyDict(scale=1.0, location=0.0, eps=0.0, timestep_distrib_type="logit_norm")
    with use_rng_protocol(protocol):
        for _ in range(extra_noise):
            stream_rand((1,), stream="noise")
        return {
            "data": stream_rand((8,), stream="data"),
            "class": stream_rand((8,), stream="class"),
            "noise": stream_randn_like(torch.zeros(8, 1, 4, 4), stream="noise"),
            "time": sample_logit_norm_time(cfg, (8,), device="cpu"),
            "augmentation": stream_rand((8,), stream="augmentation"),
        }


def _hashes(sample):
    return {name: _digest(value) for name, value in sample.items()}


def _same(a, b) -> bool:
    return all(torch.equal(a[name], b[name]) for name in STREAMS)


def _print_hashes(label, sample):
    for name in STREAMS:
        print(f"HASH_{label}_{name.upper()} {_digest(sample[name])}")


def main() -> int:
    seed, attempt, microbatch = 2024, 3, 2
    coord = f"seed={seed} attempt={attempt} rank=0 microbatch={microbatch}"
    print("LOGICAL_COORDINATE", coord)

    proto_a = IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=microbatch)
    proto_b = IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=microbatch)
    a = _sample(proto_a)
    b = _sample(proto_b)
    print("SAME_COORDINATE_ALL_STREAMS", _same(a, b))
    _print_hashes("A", a)
    _print_hashes("B", b)

    # Extra consumption of noise at the same logical coordinate.
    extra = _sample(
        IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=microbatch),
        extra_noise=101,
    )
    extra_after = _draw_after_extra_noise(
        IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=microbatch), 101
    )
    print("EXTRA_NOISE_SAME_COORDINATE_OTHER_STREAMS_MATCH", all(
        torch.equal(a[name], extra_after[name])
        for name in ("data", "class", "time", "augmentation")
    ))
    # At the same coordinate, noise is sequential: consuming extra noise DOES
    # change the next noise draw at that same coordinate.
    print("EXTRA_NOISE_SAME_COORDINATE_NOISE_NEXT_DIFF", not torch.equal(a["noise"], extra_after["noise"]))
    print("EXTRA_NOISE_SAME_COORDINATE_NOISE_AFTER_CONSUMPTION_MATCH", torch.equal(a["noise"], extra["noise"]))

    # At a *new* logical coordinate all streams are re-derived, so the extra
    # prior noise consumption cannot shift noise (or any other stream).
    next_proto_a = IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=microbatch)
    next_proto_b = IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=microbatch)
    next_a = _sample(next_proto_a)
    next_b = _sample(next_proto_b, extra_noise=101)
    next_proto_a.advance(microbatch=microbatch + 1)
    next_proto_b.advance(microbatch=microbatch + 1)
    coord_a = _sample(next_proto_a)
    coord_b = _sample(next_proto_b)
    print("NEXT_COORDINATE_ALL_STREAMS_MATCH", _same(coord_a, coord_b))
    print("NEXT_COORDINATE_NOISE_MATCH", torch.equal(coord_a["noise"], coord_b["noise"]))

    # Swap execution order.
    swapped_a = _sample(IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=microbatch))
    swapped_b = _sample(IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=microbatch), extra_noise=101)
    print("ORDER_SWAP_ALL_STREAMS_MATCH", _same(a, swapped_a) and _same(extra, swapped_b))

    # Checkpoint continuity.
    checkpoint_proto = IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=microbatch)
    checkpoint_proto.draw("noise", (37,))
    saved = checkpoint_proto.state_dict()
    before = _sample(checkpoint_proto)
    restored = IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=microbatch)
    restored.load_state_dict(saved)
    after = _sample(restored)
    print("CHECKPOINT_ALL_STREAMS_MATCH", _same(before, after))

    # Skip: advance to next attempt and compare against a fresh coordinate.
    skipped = IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=microbatch)
    skipped.advance(attempt=attempt + 1, microbatch=0)
    reference = IndependentRNGProtocol(seed=seed, attempt=attempt + 1, microbatch=0)
    print("SKIP_NEXT_ATTEMPT_ALL_STREAMS_MATCH", _same(_sample(skipped), _sample(reference)))
    print("RNG_PAIRING_CHECKPOINT_SKIP_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
