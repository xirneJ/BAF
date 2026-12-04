"""Scheme-3 V1-a / V1-b compensation networks and fixed-norm projection."""

from __future__ import annotations

import contextlib
import random
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import torch
from torch import nn

from src.experiment.scheme3.countsketch import (
    CountSketchMapping,
    build_countsketch_mapping,
)

RHO = 0.1
HIDDEN = 64
EPS = 1e-12


@contextlib.contextmanager
def isolated_init_seed(seed: int) -> Iterator[None]:
    """Temporarily seed all RNGs for compensation-network initialization."""
    py = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        random.seed(int(seed))
        np.random.seed(int(seed) % (1 << 32))
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _mlp(in_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, HIDDEN),
        nn.SiLU(),
        nn.Linear(HIDDEN, 1),
    )


class V1A(nn.Module):
    """Shared per-element MLP."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.mlp = _mlp(self.in_dim)

    def forward(self, features: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for x in features:
            if x.ndim != 2 or x.shape[1] != self.in_dim:
                raise ValueError("V1-a feature shape mismatch.")
            out.append(self.mlp(x).reshape(-1))
        return out


class V1B(nn.Module):
    """Per-layer CountSketch + shared MLP over buckets."""

    def __init__(
        self,
        in_dim: int,
        layer_names: Sequence[str],
        layer_sizes: Sequence[int],
        *,
        seed: int,
    ) -> None:
        super().__init__()
        if len(layer_names) != len(layer_sizes):
            raise ValueError("layer_names/layer_sizes length mismatch.")
        self.in_dim = int(in_dim)
        self.layer_names = tuple(str(x) for x in layer_names)
        self.layer_sizes = tuple(int(x) for x in layer_sizes)
        self.mlp = _mlp(self.in_dim)
        self.mappings: dict[str, CountSketchMapping] = {
            name: build_countsketch_mapping(seed=seed, layer_name=name, d=d)
            for name, d in zip(self.layer_names, self.layer_sizes)
        }

    def mapping_hashes(self) -> dict[str, str]:
        return {name: m.mapping_hash() for name, m in self.mappings.items()}

    def forward(self, features: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for name, x in zip(self.layer_names, features):
            if x.ndim != 2 or x.shape[1] != self.in_dim:
                raise ValueError("V1-b feature shape mismatch.")
            mapping = self.mappings[name]
            encoded = mapping.encode(x)  # [k, in_dim]
            bucket_values = self.mlp(encoded).reshape(-1)  # [k]
            out.append(mapping.decode(bucket_values))  # [d]
        return out


@dataclass(frozen=True)
class CompensationOutput:
    delta: list[torch.Tensor]
    raw_norm: torch.Tensor
    applied: bool
    reason: str


def fixed_norm_compensation(
    raw_delta: Sequence[torch.Tensor],
    g0: Sequence[torch.Tensor],
    *,
    rho: float = RHO,
) -> CompensationOutput:
    """Project the complete decoded vector to rho * ||g0||.

    Invalid/zero/non-finite raw output never becomes a valid compensation.
    """
    if len(raw_delta) != len(g0):
        raise ValueError("raw_delta/g0 tensor count mismatch.")
    raw_flat = torch.cat([torch.as_tensor(x, dtype=torch.float64).reshape(-1) for x in raw_delta])
    g0_flat = torch.cat([torch.as_tensor(x, dtype=torch.float64).reshape(-1) for x in g0])
    raw_norm = torch.linalg.vector_norm(raw_flat)
    g0_norm = torch.linalg.vector_norm(g0_flat)
    if not bool(torch.isfinite(raw_norm)) or not bool(torch.isfinite(g0_norm)):
        return CompensationOutput(
            delta=[torch.zeros_like(torch.as_tensor(x)) for x in raw_delta],
            raw_norm=raw_norm,
            applied=False,
            reason="nonfinite_norm",
        )
    if float(raw_norm) <= EPS or float(g0_norm) <= EPS:
        return CompensationOutput(
            delta=[torch.zeros_like(torch.as_tensor(x)) for x in raw_delta],
            raw_norm=raw_norm,
            applied=False,
            reason="zero_norm",
        )
    scale = float(rho) * float(g0_norm) / float(raw_norm)
    delta = [torch.as_tensor(x) * scale for x in raw_delta]
    return CompensationOutput(
        delta=delta,
        raw_norm=raw_norm,
        applied=True,
        reason="ok",
    )


def _metadata_hash(module: nn.Module, layer_names: Sequence[str], layer_sizes: Sequence[int]) -> str:
    import hashlib
    import json

    payload = {
        "layer_names": list(layer_names),
        "layer_sizes": list(layer_sizes),
        "params": {
            name: tensor.detach().cpu().tolist()
            for name, tensor in module.state_dict().items()
        },
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def build_compensation(
    variant: str,
    *,
    in_dim: int,
    layer_names: Sequence[str],
    layer_sizes: Sequence[int],
    init_seed: int,
) -> tuple[nn.Module, dict[str, object]]:
    """Build V1-a/V1-b with isolated RNG and return verifiable metadata."""
    names = [str(x) for x in layer_names]
    sizes = [int(x) for x in layer_sizes]
    with isolated_init_seed(init_seed):
        if variant == "V1-a":
            module: nn.Module = V1A(in_dim)
            mapping_hashes: dict[str, str] = {}
        elif variant == "V1-b":
            module = V1B(in_dim, names, sizes, seed=init_seed)
            mapping_hashes = module.mapping_hashes()  # type: ignore[attr-defined]
        else:
            raise ValueError(f"Unknown compensation variant: {variant!r}")
    metadata: dict[str, object] = {
        "variant": variant,
        "init_seed": int(init_seed),
        "initial_state_hash": _metadata_hash(module, names, sizes),
        "countsketch_mapping_hashes": mapping_hashes,
    }
    return module, metadata
