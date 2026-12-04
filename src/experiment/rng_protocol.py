"""Versioned independent RNG protocol for BGC P0-C.

Protocol
--------
Version: ``bgc-rng-protocol-v1``

Each random stream is derived from stable logical coordinates

    (seed, stream_name, attempt, rank, microbatch, sub_index)

so consuming more numbers from one stream can never shift another stream.
``attempt`` is the training-attempt identifier, not the successful optimizer
update counter.  The streams are:

    data, class, noise, time, augmentation

Checkpoint state records the protocol version, seed, current logical position,
and the per-stream generator states.  A checkpoint from a different protocol
version or seed is rejected rather than silently reinterpreted.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterable

import torch

RNG_PROTOCOL_VERSION = "bgc-rng-protocol-v1"
RNG_STREAMS = ("data", "class", "noise", "time", "augmentation")


def _current_world_size() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_world_size())
    return 1


def aggregate_rank_states(rank_states: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a checkpoint-safe aggregate of per-rank local RNG states.

    The aggregate must only be constructed after every rank's local state has
    been collected.  It never substitutes rank 0 for another rank.
    """
    if not rank_states:
        raise RNGProtocolError("Cannot aggregate an empty RNG state list.")
    ordered = sorted(rank_states, key=lambda item: int(item["rank"]))
    ranks = [int(item["rank"]) for item in ordered]
    if ranks != list(range(len(ordered))):
        raise RNGProtocolError(
            f"RNG rank states must cover 0..N-1 exactly, got {ranks!r}."
        )
    first = ordered[0]
    version = first.get("protocol_version")
    seed = int(first["seed"])
    device = first.get("generator_device")
    for item in ordered:
        if item.get("protocol_version") != version:
            raise RNGProtocolError("RNG rank states use different protocol versions.")
        if int(item["seed"]) != seed:
            raise RNGProtocolError("RNG rank states use different seeds.")
        if item.get("generator_device") != device:
            raise RNGProtocolError("RNG rank states use different generator devices.")
    return {
        "protocol_version": version,
        "seed": seed,
        "world_size": len(ordered),
        "generator_device": device,
        "states_by_rank": {int(item["rank"]): item for item in ordered},
    }


_ACTIVE_PROTOCOL: ContextVar["IndependentRNGProtocol | None"] = ContextVar(
    "bgc_active_rng_protocol", default=None
)


@contextmanager
def use_rng_protocol(protocol: "IndependentRNGProtocol"):
    """Make ``protocol`` available to real loss/sampling call sites."""
    token = _ACTIVE_PROTOCOL.set(protocol)
    try:
        yield protocol
    finally:
        _ACTIVE_PROTOCOL.reset(token)


def active_protocol() -> "IndependentRNGProtocol | None":
    return _ACTIVE_PROTOCOL.get()


def active_generator(stream: str) -> torch.Generator | None:
    protocol = active_protocol()
    if protocol is None:
        return None
    return protocol.generator(stream)


def stream_rand(
    shape: tuple[int, ...] | int,
    *,
    stream: str,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if isinstance(shape, int):
        shape = (shape,)
    generator = active_generator(stream)
    if generator is None:
        return torch.rand(shape, device=device, dtype=dtype)
    generated = torch.rand(
        shape, generator=generator, device=generator.device, dtype=dtype
    )
    target = torch.device(device)
    return generated if generated.device == target else generated.to(target)


def stream_randn(
    shape: tuple[int, ...] | int,
    *,
    stream: str,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if isinstance(shape, int):
        shape = (shape,)
    generator = active_generator(stream)
    if generator is None:
        return torch.randn(shape, device=device, dtype=dtype)
    generated = torch.randn(
        shape, generator=generator, device=generator.device, dtype=dtype
    )
    target = torch.device(device)
    return generated if generated.device == target else generated.to(target)


def stream_randn_like(
    tensor: torch.Tensor, *, stream: str
) -> torch.Tensor:
    generator = active_generator(stream)
    if generator is None:
        return torch.randn_like(tensor)
    generated = torch.randn(
        tensor.shape,
        generator=generator,
        device=generator.device,
        dtype=tensor.dtype,
    )
    return generated if generated.device == tensor.device else generated.to(tensor.device)


def stream_rand_scalar(*, stream: str) -> float:
    """Draw one scalar in [0, 1) from an active independent stream."""
    return float(stream_rand((1,), stream=stream).item())


def stream_choice(values: Iterable[Any], *, stream: str) -> Any:
    """Choose one Python value, using the active stream when available."""
    values = list(values)
    if not values:
        raise ValueError("stream_choice requires a non-empty sequence.")
    generator = active_generator(stream)
    if generator is None:
        import numpy as np

        return values[int(np.random.randint(len(values)))]
    index = int(
        torch.randint(
            len(values), (1,), generator=generator, device=generator.device
        ).item()
    )
    return values[index]


class RNGProtocolError(RuntimeError):
    pass


def _canonical_payload(parts: Iterable[Any]) -> bytes:
    return json.dumps(list(parts), sort_keys=True, separators=(",", ":")).encode("utf-8")


def derive_seed(
    seed: int,
    stream: str,
    attempt: int,
    rank: int,
    microbatch: int,
    sub_index: int = 0,
) -> int:
    """Derive a stable 63-bit seed from logical coordinates."""
    if stream not in RNG_STREAMS:
        raise RNGProtocolError(f"Unknown RNG stream: {stream!r}.")
    if attempt < 0 or rank < 0 or microbatch < 0 or sub_index < 0:
        raise RNGProtocolError("RNG coordinates must be non-negative.")
    digest = hashlib.blake2b(
        _canonical_payload(
            (
                RNG_PROTOCOL_VERSION,
                int(seed),
                stream,
                int(attempt),
                int(rank),
                int(microbatch),
                int(sub_index),
            )
        ),
        digest_size=8,
    ).digest()
    # Keep it in the signed 63-bit range accepted by torch.Generator.manual_seed.
    return int.from_bytes(digest, "big") % (1 << 63)


def make_generator(
    seed: int,
    stream: str,
    attempt: int,
    rank: int,
    microbatch: int,
    sub_index: int = 0,
    device: torch.device | None = None,
) -> torch.Generator:
    generator = torch.Generator(device=device) if device is not None else torch.Generator()
    generator.manual_seed(
        derive_seed(seed, stream, attempt, rank, microbatch, sub_index)
    )
    return generator


class IndependentRNGProtocol:
    """Checkpointable collection of independent per-stream generators."""

    def __init__(
        self,
        seed: int,
        rank: int = 0,
        *,
        attempt: int = 0,
        microbatch: int = 0,
        version: str = RNG_PROTOCOL_VERSION,
        device: torch.device | str | None = None,
    ):
        if version != RNG_PROTOCOL_VERSION:
            raise RNGProtocolError(f"Unsupported RNG protocol version: {version!r}.")
        if rank < 0 or attempt < 0 or microbatch < 0:
            raise RNGProtocolError("RNG position must be non-negative.")
        self.version = version
        self.seed = int(seed)
        self.rank = int(rank)
        self.attempt = int(attempt)
        self.microbatch = int(microbatch)
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self._generators = {
            stream: make_generator(
                self.seed, stream, self.attempt, self.rank, self.microbatch,
                device=self.device,
            )
            for stream in RNG_STREAMS
        }

    def generator(self, stream: str) -> torch.Generator:
        if stream not in self._generators:
            raise RNGProtocolError(f"Unknown RNG stream: {stream!r}.")
        return self._generators[stream]

    def draw(
        self,
        stream: str,
        shape: tuple[int, ...] | int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        generator = self.generator(stream)
        if isinstance(shape, int):
            shape = (shape,)
        # rand/randn use the explicit generator and therefore do not touch the
        # training loop's global RNG.
        return torch.rand(shape, generator=generator, dtype=dtype, device=device)

    def draw_normal(
        self,
        stream: str,
        shape: tuple[int, ...] | int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        generator = self.generator(stream)
        if isinstance(shape, int):
            shape = (shape,)
        return torch.randn(shape, generator=generator, dtype=dtype, device=device)

    def advance(self, *, attempt: int | None = None, microbatch: int | None = None) -> None:
        """Advance logical position while preserving independent streams.

        Streams whose logical coordinates changed are re-derived from the new
        coordinates.  This makes skip/partial recovery deterministic: a skip
        only advances ``attempt`` and cannot shift another stream's sequence.
        """
        new_attempt = self.attempt if attempt is None else int(attempt)
        new_microbatch = self.microbatch if microbatch is None else int(microbatch)
        if new_attempt < 0 or new_microbatch < 0:
            raise RNGProtocolError("RNG position must be non-negative.")
        self.attempt = new_attempt
        self.microbatch = new_microbatch
        for stream in RNG_STREAMS:
            self._generators[stream] = make_generator(
                self.seed, stream, self.attempt, self.rank, self.microbatch,
                device=self.device,
            )

    def state_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.version,
            "seed": self.seed,
            "rank": self.rank,
            "world_size": _current_world_size(),
            "generator_device": str(self.device),
            "attempt": self.attempt,
            "microbatch": self.microbatch,
            "stream_states": {
                stream: generator.get_state().clone()
                for stream, generator in self._generators.items()
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        # New checkpoints contain one local state per rank.  Select only this
        # rank's state; never substitute rank 0 for another rank.
        if "states_by_rank" in state:
            saved_world_size = int(state.get("world_size", 0))
            current_world_size = _current_world_size()
            if saved_world_size != current_world_size:
                raise RNGProtocolError(
                    f"Checkpoint RNG world_size {saved_world_size} does not match "
                    f"current world_size {current_world_size}."
                )
            rank_states = state.get("states_by_rank")
            if not isinstance(rank_states, dict):
                raise RNGProtocolError("Checkpoint RNG states_by_rank must be a dict.")
            if self.rank not in rank_states:
                raise RNGProtocolError(
                    f"Checkpoint has no RNG state for rank {self.rank}."
                )
            state = rank_states[self.rank]

        version = state.get("protocol_version")
        if version != RNG_PROTOCOL_VERSION:
            raise RNGProtocolError(
                f"Checkpoint RNG protocol version {version!r} is not "
                f"{RNG_PROTOCOL_VERSION!r}."
            )
        if int(state["seed"]) != self.seed:
            raise RNGProtocolError(
                f"Checkpoint RNG seed {state['seed']!r} does not match {self.seed!r}."
            )
        if int(state["rank"]) != self.rank:
            raise RNGProtocolError(
                f"Checkpoint RNG rank {state['rank']!r} does not match {self.rank!r}."
            )
        saved_world_size = state.get("world_size")
        if saved_world_size is not None and int(saved_world_size) != _current_world_size():
            raise RNGProtocolError(
                f"Checkpoint RNG world_size {saved_world_size!r} does not match "
                f"current world_size {_current_world_size()}."
            )
        saved_device = state.get("generator_device")
        if saved_device is not None and torch.device(saved_device) != self.device:
            raise RNGProtocolError(
                f"Checkpoint RNG generator device {saved_device!r} does not match "
                f"{str(self.device)!r}."
            )
        self.attempt = int(state["attempt"])
        self.microbatch = int(state["microbatch"])
        stream_states = state.get("stream_states")
        if not isinstance(stream_states, dict) or set(stream_states) != set(RNG_STREAMS):
            raise RNGProtocolError("Checkpoint RNG state must contain all named streams.")
        for stream, generator_state in stream_states.items():
            self._generators[stream].set_state(generator_state)

    def next_microbatch(self) -> "IndependentRNGProtocol":
        self.advance(microbatch=self.microbatch + 1)
        return self

    def next_attempt(self) -> "IndependentRNGProtocol":
        self.advance(attempt=self.attempt + 1, microbatch=0)
        return self


def paired_draw(
    seed: int,
    stream: str,
    attempt: int,
    rank: int,
    microbatch: int,
    shape: tuple[int, ...] | int,
    *,
    sub_index: int = 0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Draw directly from a stable logical index; no shared cursor."""
    generator = make_generator(seed, stream, attempt, rank, microbatch, sub_index)
    if isinstance(shape, int):
        shape = (shape,)
    return torch.rand(shape, generator=generator, dtype=dtype, device=device)


def paired_draw_normal(
    seed: int,
    stream: str,
    attempt: int,
    rank: int,
    microbatch: int,
    shape: tuple[int, ...] | int,
    *,
    sub_index: int = 0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    generator = make_generator(seed, stream, attempt, rank, microbatch, sub_index)
    if isinstance(shape, int):
        shape = (shape,)
    return torch.randn(shape, generator=generator, dtype=dtype, device=device)
