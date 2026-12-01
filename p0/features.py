"""P0 V1 feature builder and chunked MLP (CPU, float64).

Frozen V1 input spec (v3.14): base 24 features + 2K global projection features.

Feature order (exactly 24, all detached in real use):
 1 gD_e            2 gI_e            3 abs_gD          4 abs_gI
 5 sg_gD           6 sg_gI           7 m_e             8 v_e
 9 sqrt_v         10 theta_e        11 abs_theta      12 log_normD_l
13 log_normI_l    14 cos_l          15 log_norm_theta_l
16 progress       17 ema_normD      18 ema_normI      19 ema_norm0
20 ema_cos        21 ratio_norm     22 ema_comp_ratio 23 ema_cos_gu
24 ema_norm_u_ratio
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

BASE_FEATURE_NAMES: List[str] = [
    "gD_e",
    "gI_e",
    "abs_gD",
    "abs_gI",
    "sg_gD",
    "sg_gI",
    "m_e",
    "v_e",
    "sqrt_v",
    "theta_e",
    "abs_theta",
    "log_normD_l",
    "log_normI_l",
    "cos_l",
    "log_norm_theta_l",
    "progress",
    "ema_normD",
    "ema_normI",
    "ema_norm0",
    "ema_cos",
    "ratio_norm",
    "ema_comp_ratio",
    "ema_cos_gu",
    "ema_norm_u_ratio",
]

GLOBAL_FEATURE_NAMES = [
    "progress",
    "ema_normD",
    "ema_normI",
    "ema_norm0",
    "ema_cos",
    "ratio_norm",
    "ema_comp_ratio",
    "ema_cos_gu",
    "ema_norm_u_ratio",
]


def _rms(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(torch.mean(x * x) + eps)


def _clip5(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, -5.0, 5.0)


def build_v1_features(
    layers: Sequence[Dict[str, torch.Tensor]],
    global_features: Dict[str, float],
    *,
    projections: Optional[Sequence[Sequence[float]]] = None,
    eps: float = 1e-8,
) -> Dict[str, object]:
    """Build the [P, 24+2K] V1 feature matrix for a list of parameter blocks.

    ``layers`` entries must provide 1-D float64 tensors ``gD, gI, m, v, theta``.
    ``global_features`` provides the 9 frozen global scalars.
    ``projections`` is a sequence of K pairs ``(s_k^D, s_k^I)`` (global scalars).
    """
    if len(global_features) != len(GLOBAL_FEATURE_NAMES):
        raise ValueError("global_features must have exactly 9 frozen entries")
    for name in GLOBAL_FEATURE_NAMES:
        if name not in global_features:
            raise ValueError(f"missing global feature: {name}")

    proj = list(projections) if projections is not None else []
    K = len(proj)
    d_in = 24 + 2 * K
    names = list(BASE_FEATURE_NAMES)
    for k in range(K):
        names.append(f"projD_{k}")
        names.append(f"projI_{k}")

    global_cols = [
        torch.as_tensor(float(global_features[n]), dtype=torch.float64)
        for n in GLOBAL_FEATURE_NAMES
    ]
    proj_cols: List[torch.Tensor] = []
    for sD, sI in proj:
        proj_cols.append(torch.as_tensor(float(sD), dtype=torch.float64))
        proj_cols.append(torch.as_tensor(float(sI), dtype=torch.float64))

    blocks: List[torch.Tensor] = []
    for layer in layers:
        gD = torch.as_tensor(layer["gD"], dtype=torch.float64).reshape(-1)
        gI = torch.as_tensor(layer["gI"], dtype=torch.float64).reshape(-1)
        m = torch.as_tensor(layer["m"], dtype=torch.float64).reshape(-1)
        v = torch.as_tensor(layer["v"], dtype=torch.float64).reshape(-1)
        theta = torch.as_tensor(layer["theta"], dtype=torch.float64).reshape(-1)
        if not (gD.numel() == gI.numel() == m.numel() == v.numel() == theta.numel()):
            raise ValueError("all per-layer tensors must have the same numel")

        rms_D = _rms(gD, eps)
        rms_I = _rms(gI, eps)
        rms_m = _rms(m, eps)
        rms_v = _rms(v, eps)
        rms_sqrtv = _rms(torch.sqrt(torch.clamp(v, min=0.0)), eps)
        rms_theta = _rms(theta, eps)

        gD_e = _clip5(gD / (rms_D + eps))
        gI_e = _clip5(gI / (rms_I + eps))
        m_e = _clip5(m / (rms_m + eps))
        v_e = _clip5(v / (rms_v + eps))
        sqrt_v = _clip5(torch.sqrt(torch.clamp(v, min=0.0)) / (rms_sqrtv + eps))
        theta_e = _clip5(theta / (rms_theta + eps))

        per_elem = [
            gD_e,
            gI_e,
            torch.abs(gD_e),
            torch.abs(gI_e),
            torch.sign(gD),
            torch.sign(gI),
            m_e,
            v_e,
            sqrt_v,
            theta_e,
            torch.abs(theta_e),
        ]
        n_l = gD.numel()
        layer_scalars = torch.tensor(
            [
                float(torch.log1p(torch.linalg.vector_norm(gD)).item()),
                float(torch.log1p(torch.linalg.vector_norm(gI)).item()),
                float(
                    (torch.dot(gD, gI) / (rms_D * rms_I * n_l + eps)).item()
                ),
                float(torch.log1p(torch.linalg.vector_norm(theta)).item()),
            ],
            dtype=torch.float64,
        )
        layer_cols = [layer_scalars[j].expand(n_l) for j in range(4)]
        gcols = [c.expand(n_l) for c in global_cols] + [
            c.expand(n_l) for c in proj_cols
        ]
        blocks.append(torch.stack(per_elem + layer_cols + gcols, dim=1))

    if not blocks:
        return {
            "features": torch.zeros((0, d_in), dtype=torch.float64),
            "names": names,
            "d_in": d_in,
            "K": K,
        }
    feats = torch.cat(blocks, dim=0)
    if feats.shape[1] != d_in:
        raise AssertionError(f"feature dim mismatch: {feats.shape[1]} != {d_in}")
    return {"features": feats, "names": names, "d_in": d_in, "K": K}


def feature_slices(layers: Sequence[Dict[str, torch.Tensor]]) -> List[slice]:
    sizes = [torch.as_tensor(layer["gD"]).numel() for layer in layers]
    out: List[slice] = []
    start = 0
    for s in sizes:
        out.append(slice(start, start + s))
        start += s
    return out


class V1MLP(nn.Module):
    """Per-parameter shared MLP: d_in -> H -> H -> 1."""

    def __init__(self, d_in: int, hidden: int = 16):
        super().__init__()
        self.d_in = int(d_in)
        self.hidden = int(hidden)
        self.l1 = nn.Linear(d_in, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.l3 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.l1(x))
        h = torch.relu(self.l2(h))
        return self.l3(h).squeeze(-1)

    def forward_chunked(self, x: torch.Tensor, chunk_size: int = 256) -> torch.Tensor:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        outs = []
        for start in range(0, x.shape[0], chunk_size):
            outs.append(self.forward(x[start : start + chunk_size]))
        return torch.cat(outs, dim=0)
