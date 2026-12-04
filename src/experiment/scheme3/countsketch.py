"""Frozen per-layer CountSketch primitive for scheme-3 V1-b.

Algorithm: cs-sha256-v1
  K_l = min(8, d_l)
  key = (seed, layer_name, d_l, K_l)
  every parameter element maps to one bucket and one +/-1 sign
  encode: E_l = S_l X_l
  decode: Delta_l = S_l^T (D_l U_l), D_l = 1/count_l, empty bucket -> 0
  no occupancy normalization
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import torch

COUNT_SKETCH_VERSION = "cs-sha256-v1"
MAX_BUCKETS = 8


def _key(seed: int, layer_name: str, d: int, k: int) -> str:
    payload = {
        "version": COUNT_SKETCH_VERSION,
        "seed": int(seed),
        "layer_name": str(layer_name),
        "d": int(d),
        "k": int(k),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _bucket_sign(key: str, index: int, k: int) -> tuple[int, int]:
    digest = hashlib.sha256(f"{key}:{int(index)}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big")
    bucket = value % int(k)
    sign = 1 if (digest[8] & 1) == 0 else -1
    return bucket, sign


@dataclass(frozen=True)
class CountSketchMapping:
    seed: int
    layer_name: str
    d: int
    k: int
    buckets: torch.Tensor
    signs: torch.Tensor

    def __post_init__(self) -> None:
        if self.k != min(MAX_BUCKETS, self.d):
            raise ValueError(
                f"CountSketch K must be min(8, d); got d={self.d}, k={self.k}."
            )
        if self.buckets.shape != (self.d,) or self.signs.shape != (self.d,):
            raise ValueError("CountSketch mapping tensors have wrong shape.")

    def mapping_hash(self) -> str:
        payload = {
            "version": COUNT_SKETCH_VERSION,
            "seed": self.seed,
            "layer_name": self.layer_name,
            "d": self.d,
            "k": self.k,
            "buckets": self.buckets.tolist(),
            "signs": self.signs.tolist(),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        """features: [d, in_dim] -> [k, in_dim]."""
        if features.shape[0] != self.d:
            raise ValueError("CountSketch feature dimension mismatch.")
        out = torch.zeros(
            (self.k, features.shape[1]),
            dtype=features.dtype,
            device=features.device,
        )
        signed = features * self.signs.to(features.dtype).unsqueeze(1)
        out.index_add_(0, self.buckets.to(features.device), signed)
        return out

    def decode(self, bucket_values: torch.Tensor) -> torch.Tensor:
        """bucket_values: [k] -> [d] with D_l=1/count and empty-bucket zero."""
        if bucket_values.shape != (self.k,):
            raise ValueError("CountSketch bucket values must have shape [k].")
        counts = torch.bincount(
            self.buckets, minlength=self.k
        ).to(dtype=bucket_values.dtype, device=bucket_values.device)
        inv = torch.where(counts > 0, counts.reciprocal(), torch.zeros_like(counts))
        per_bucket = bucket_values * inv
        return per_bucket[self.buckets.to(bucket_values.device)] * self.signs.to(
            bucket_values.dtype, copy=False
        )


def build_countsketch_mapping(
    *, seed: int, layer_name: str, d: int
) -> CountSketchMapping:
    k = min(MAX_BUCKETS, int(d))
    if k <= 0:
        raise ValueError("CountSketch requires d > 0.")
    key = _key(seed, layer_name, d, k)
    buckets = []
    signs = []
    for index in range(d):
        bucket, sign = _bucket_sign(key, index, k)
        buckets.append(bucket)
        signs.append(sign)
    return CountSketchMapping(
        seed=int(seed),
        layer_name=str(layer_name),
        d=int(d),
        k=k,
        buckets=torch.tensor(buckets, dtype=torch.long),
        signs=torch.tensor(signs, dtype=torch.float64),
    )
