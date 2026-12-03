#!/usr/bin/env python
"""Single-GPU/CPU real-sampling RNG pairing report for two BGC configs."""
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


def _digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()


def _sample(protocol, config_id: str, extra_noise: int = 0):
    cfg = EasyDict(scale=1.0, location=0.0, eps=0.0, timestep_distrib_type="logit_norm")
    with use_rng_protocol(protocol):
        # Real loss time sampling path.
        time = sample_logit_norm_time(cfg, (8,), device="cpu")
        # Real loss noise/class path representatives.
        noise = stream_randn_like(torch.zeros(8, 1, 4, 4), stream="noise")
        cls = stream_rand((8,), stream="class")
        if extra_noise:
            for _ in range(extra_noise):
                stream_rand((1,), stream="noise")
    return {"config": config_id, "time": time, "noise": noise, "class": cls}


def main() -> int:
    seed = 2024
    attempt = 3
    a = _sample(IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=2), "A")
    # Config B consumes extra noise; pairing must survive.
    b = _sample(
        IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=2),
        "B",
        extra_noise=101,
    )
    for stream in ("time", "noise", "class"):
        if not torch.equal(a[stream], b[stream]):
            print(f"RNG_PAIRING_FAIL stream={stream}")
            return 1
    print("RNG_PAIRING_OK A/B")
    print("HASH_TIME", _digest(a["time"]))
    print("HASH_NOISE", _digest(a["noise"]))
    print("HASH_CLASS", _digest(a["class"]))

    # Checkpoint continuity and skip/next-attempt coordinates.
    protocol = IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=2)
    protocol.draw("noise", (37,))
    saved = protocol.state_dict()
    before = _sample(protocol, "checkpoint")
    restored = IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=2)
    restored.load_state_dict(saved)
    after = _sample(restored, "checkpoint")
    if any(not torch.equal(before[k], after[k]) for k in ("time", "noise", "class")):
        print("RNG_PAIRING_FAIL checkpoint")
        return 1
    skipped = IndependentRNGProtocol(seed=seed, attempt=attempt, microbatch=2)
    skipped.advance(attempt=attempt + 1, microbatch=0)
    reference = IndependentRNGProtocol(seed=seed, attempt=attempt + 1, microbatch=0)
    if not torch.equal(
        _sample(skipped, "skip")["time"], _sample(reference, "reference")["time"]
    ):
        print("RNG_PAIRING_FAIL skip")
        return 1
    print("RNG_PAIRING_CHECKPOINT_SKIP_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
