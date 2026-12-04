"""Scheme-3 I1 / I4-G input features.

I1: per-parameter-element [g_D, g_I] (dimension 2).
I4-G: [g_D, g_I, g_D/||g_D||, g_I/||g_I||, cos(g_D,g_I)] (dimension 5).

The norm and cosine are global over the complete parameter space, not per layer.
Inputs must be the weighted batch gradients from the frozen main objective.
"""

from __future__ import annotations

from typing import Sequence

import torch

SCHEME3_INPUT_VERSION = "scheme3-i1-i4g-v1"
EPS = 1e-12


def _as_list(grads: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    if len(grads) == 0:
        raise ValueError("Scheme-3 inputs require at least one parameter tensor.")
    result = [torch.as_tensor(g, dtype=torch.float64) for g in grads]
    for g in result:
        if g.ndim == 0:
            raise ValueError("Gradient tensors must have at least one dimension.")
    return result


def _flatten(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.reshape(-1) for t in tensors])


def build_i1_features(
    grads_d: Sequence[torch.Tensor],
    grads_i: Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    """Return per-tensor [numel, 2] I1 features."""
    d = _as_list(grads_d)
    i = _as_list(grads_i)
    if len(d) != len(i):
        raise ValueError("g_D and g_I must have the same number of tensors.")
    out: list[torch.Tensor] = []
    for gd, gi in zip(d, i):
        if gd.shape != gi.shape:
            raise ValueError(f"g_D/g_I shape mismatch: {gd.shape} vs {gi.shape}.")
        out.append(torch.stack([gd.reshape(-1), gi.reshape(-1)], dim=1))
    return out


def build_i4_features(
    grads_d: Sequence[torch.Tensor],
    grads_i: Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    """Return per-tensor [numel, 5] I4-G features.

    Invalid (non-finite or near-zero) global norms/cosine produce zeros for the
    affected derived columns; the validity is represented by the caller's masks.
    """
    d = _as_list(grads_d)
    i = _as_list(grads_i)
    if len(d) != len(i):
        raise ValueError("g_D and g_I must have the same number of tensors.")
    flat_d = _flatten(d)
    flat_i = _flatten(i)
    norm_d = torch.linalg.vector_norm(flat_d)
    norm_i = torch.linalg.vector_norm(flat_i)
    valid_norm_d = bool(torch.isfinite(norm_d) and norm_d > EPS)
    valid_norm_i = bool(torch.isfinite(norm_i) and norm_i > EPS)
    cos = torch.zeros((), dtype=torch.float64)
    if valid_norm_d and valid_norm_i:
        cos = torch.dot(flat_d, flat_i) / (norm_d * norm_i)
        cos = torch.nan_to_num(cos, nan=0.0, posinf=0.0, neginf=0.0)
        cos = torch.clamp(cos, -1.0, 1.0)
    dn = flat_d / norm_d if valid_norm_d else torch.zeros_like(flat_d)
    inn = flat_i / norm_i if valid_norm_i else torch.zeros_like(flat_i)
    out: list[torch.Tensor] = []
    offset = 0
    for gd, gi in zip(d, i):
        if gd.shape != gi.shape:
            raise ValueError(f"g_D/g_I shape mismatch: {gd.shape} vs {gi.shape}.")
        n = gd.numel()
        out.append(
            torch.stack(
                [
                    gd.reshape(-1),
                    gi.reshape(-1),
                    dn[offset:offset + n],
                    inn[offset:offset + n],
                    cos.expand(n),
                ],
                dim=1,
            )
        )
        offset += n
    return out
