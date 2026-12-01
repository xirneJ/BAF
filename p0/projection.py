"""P0 stable span projection (CPU, float64).

Frozen requirements (v3.14):
- global projection (one span over all parameters) and per-block projection are
  *different experimental settings*; both must be available and never mixed;
- rank-1 fallback when the two gradients are numerically collinear;
- parameter-space orthogonal decomposition: ``du = du_parallel + du_perp``,
  with ``du_perp`` orthogonal to both g_D and g_I;
- numerical robustness for extreme scales (no NaN/Inf, float64).

The implementation uses a normalized Gram-Schmidt basis (QR) rather than the
naive 2x2 solve; no CUDA, no training.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch

from .numerics import stable_norm


def _project_global(gD, gI, du, *, tau_rank: float = 1e-8, eps: float = 1e-12):
    gD = torch.as_tensor(gD, dtype=torch.float64).reshape(-1)
    gI = torch.as_tensor(gI, dtype=torch.float64).reshape(-1)
    du = torch.as_tensor(du, dtype=torch.float64).reshape(-1)
    nD, _ = stable_norm(gD)
    nI, _ = stable_norm(gI)
    a = float(torch.dot(gD, gD).item())
    b = float(torch.dot(gI, gI).item())
    if float(nD.item()) == 0.0 or float(nI.item()) == 0.0:
        # degenerate: project onto the surviving direction (if any).
        # Note: a *tiny but nonzero* norm is NOT treated as zero (v3.14).
        if float(nD.item()) > 0.0:
            par = (torch.dot(gD, du) / a) * gD
            perp = du - par
            return par, perp, {"rank1": True, "reason": "gI=0"}
        if float(nI.item()) > 0.0:
            par = (torch.dot(gI, du) / b) * gI
            perp = du - par
            return par, perp, {"rank1": True, "reason": "gD=0"}
        return torch.zeros_like(du), du.clone(), {"rank1": True, "reason": "both=0"}

    q1 = gD / nD
    r = gI - torch.dot(gI, q1) * q1
    nr = float(torch.linalg.vector_norm(r).item())
    if nr <= tau_rank * max(float(nI.item()), 1e-300):
        par = torch.dot(q1, du) * q1
        perp = du - par
        return par, perp, {"rank1": True, "reason": "collinear"}

    q2 = r / nr
    par = torch.dot(q1, du) * q1 + torch.dot(q2, du) * q2
    perp = du - par
    return par, perp, {"rank1": False, "reason": "rank2"}


def project_span(
    gD,
    gI,
    du,
    *,
    mode: str = "global",
    block_slices: Sequence[slice] | None = None,
    tau_rank: float = 1e-8,
    eps: float = 1e-12,
) -> Dict:
    """Project ``du`` onto span(gD, gI).

    ``mode='global'`` uses one span over the whole vector.
    ``mode='block'`` uses one span per block (``block_slices`` required); this is
    a distinct experimental setting, never a shortcut for global projection.
    """
    gD = torch.as_tensor(gD, dtype=torch.float64).reshape(-1)
    gI = torch.as_tensor(gI, dtype=torch.float64).reshape(-1)
    du = torch.as_tensor(du, dtype=torch.float64).reshape(-1)
    if mode == "global":
        par, perp, info = _project_global(gD, gI, du, tau_rank=tau_rank, eps=eps)
        return {
            "parallel": par,
            "perpendicular": perp,
            "info": info,
            "mode": "global",
        }
    if mode != "block":
        raise ValueError("mode must be 'global' or 'block'")
    if block_slices is None:
        raise ValueError("block_slices is required for mode='block'")
    par = torch.zeros_like(du)
    perp = torch.zeros_like(du)
    infos: List[Dict] = []
    for sl in block_slices:
        p, q, info = _project_global(
            gD[sl], gI[sl], du[sl], tau_rank=tau_rank, eps=eps
        )
        par[sl] = p
        perp[sl] = q
        infos.append(info)
    return {
        "parallel": par,
        "perpendicular": perp,
        "info": {"blocks": infos, "rank1_any": any(i["rank1"] for i in infos)},
        "mode": "block",
    }


def random_orthogonal_to_span(
    gD, gI, *, seed: int = 0, tau_rank: float = 1e-8, eps: float = 1e-12
):
    """Random direction orthogonal to span(gD, gI) (Random-orth control)."""
    gen = torch.Generator().manual_seed(int(seed))
    gD = torch.as_tensor(gD, dtype=torch.float64).reshape(-1)
    gI = torch.as_tensor(gI, dtype=torch.float64).reshape(-1)
    z = torch.randn(gD.numel(), generator=gen, dtype=torch.float64)
    par, perp, info = _project_global(gD, gI, z, tau_rank=tau_rank, eps=eps)
    return perp, info
