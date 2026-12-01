"""P0 numerical primitives frozen by v3.14.

Covers:
- LASSQ/DNRM2-style stable norm (scaled sum of squares),
- float64 normal/subnormal/intermediate-underflow flags,
- stable cosine (fsum only reduces *summation* error; product rounding remains),
- scaled-space Gram auxiliary quantities (a, b, c, det, lambda1, lambda2),
- SVD/QR-primary classification with explicit independent flags:
    absolute_near_rank_deficient, ratio_near_rank_deficient,
    precision_floor_flag, rank_deficient_below_precision_floor,
- Gram/SVD consistency diagnostics (never overrides SVD classification).

All tensors are float64 CPU. No CUDA, no training.
"""

from __future__ import annotations

import math
from typing import Dict

import torch

EPS64 = torch.finfo(torch.float64).eps
MIN_NORMAL64 = torch.finfo(torch.float64).tiny  # smallest positive *normal*
# Smallest positive subnormal: tiny * eps ~= 4.94e-324.
MIN_SUBNORMAL64 = MIN_NORMAL64 * EPS64

# Frozen constants (v3.14). Kept here so tests and P0 scripts share one source.
EMPTY = 0.0


def as64(x) -> torch.Tensor:
    """Flatten to float64 CPU tensor."""
    return torch.as_tensor(x, dtype=torch.float64).reshape(-1).cpu()


def numeric_flags(x) -> Dict[str, float]:
    """Distinguish min-normal, min-subnormal and intermediate underflow.

    The flags are *diagnostics*: they never silently rewrite the data. A caller
    that sees ``overflow``/``precision_insufficient`` must record an anomaly
    instead of treating the value as exact (v3.14 section 3).
    """
    x = as64(x)
    flags = {
        "overflow": False,
        "input_subnormal_count": 0,
        "intermediate_underflow_count": 0,
        "min_normal": MIN_NORMAL64,
        "min_subnormal": MIN_SUBNORMAL64,
    }
    if x.numel() == 0:
        return flags
    absx = torch.abs(x)
    amax = torch.max(absx)
    if not torch.isfinite(amax).item():
        flags["overflow"] = True
        return flags
    flags["input_subnormal_count"] = int(
        ((absx > 0) & (absx < MIN_NORMAL64)).sum().item()
    )
    if amax.item() > 0:
        y = x / amax
        # squared component underflowed to zero in the scaled representation
        flags["intermediate_underflow_count"] = int(
            ((torch.abs(y) > 0) & (y * y == 0)).sum().item()
        )
    return flags


def stable_norm(x, *, check_range: bool = False):
    """LASSQ/DNRM2-style stable Euclidean norm (float64).

    Returns ``(value, flags)``. Scaling reduces intermediate overflow/underflow
    risk; it does NOT guarantee exactness when the true norm is outside the
    float64 representable range (v3.14 section 3).
    """
    x = as64(x)
    flags = numeric_flags(x) if check_range else {}
    if x.numel() == 0:
        return torch.zeros((), dtype=torch.float64), flags
    absx = torch.abs(x)
    amax = torch.max(absx)
    if not torch.isfinite(amax).item():
        flags["overflow"] = True
        return torch.tensor(float("inf"), dtype=torch.float64), flags
    if amax.item() == 0:
        return torch.zeros((), dtype=torch.float64), flags
    y = x / amax
    ssq = torch.sum(y * y)
    val = amax * torch.sqrt(ssq)
    if not torch.isfinite(val).item():
        flags["overflow"] = True
    return val, flags


def kahan_sum(values) -> float:
    vals = [float(v) for v in values]
    s = 0.0
    c = 0.0
    for v in vals:
        y = v - c
        t = s + y
        c = (t - s) - y
        s = t
    return s


def neumaier_sum(values) -> float:
    vals = [float(v) for v in values]
    s = 0.0
    c = 0.0
    for v in vals:
        t = s + v
        if abs(s) >= abs(v):
            c += (s - t) + v
        else:
            c += (v - t) + s
        s = t
    return s + c


def stable_cos(gD, gI, *, check_range: bool = False) -> Dict[str, object]:
    """Normalized dot product in [-1, 1].

    ``fsum`` reduces the *summation* error only; the per-product rounding of
    each ``ghat_D,i * ghat_I,i`` is not removed. This definition is frozen and
    must not be changed (v3.14 section 4.1).
    """
    gD = as64(gD)
    gI = as64(gI)
    nD, fD = stable_norm(gD, check_range=check_range)
    nI, fI = stable_norm(gI, check_range=check_range)
    out = {
        "defined": bool(nD.item() > 0 and nI.item() > 0),
        "nD": float(nD.item()),
        "nI": float(nI.item()),
        "flags": {"gD": fD, "gI": fI},
    }
    if not out["defined"]:
        out["cos"] = 0.0
        return out
    prod = (gD / nD) * (gI / nI)
    vals = prod.tolist()
    out["cos_fsum"] = math.fsum(vals)
    out["cos_kahan"] = kahan_sum(vals)
    out["cos_neumaier"] = neumaier_sum(vals)
    out["cos"] = out["cos_fsum"]
    return out


def scaled_gram(gD, gI, *, eps_g_abs: float = 1e-12, c_neg: float = 100.0) -> Dict:
    """Gram auxiliary quantities computed in the scaled space.

    Frozen definition (v3.14 section 4.2): scale by
    ``G_ref = max(nD, nI, eps_g_abs)``; compute ``a_t, b_t, c_t, det_t`` there;
    recover ``a = a_t*G_ref^2``, ``det = det_t*G_ref^4``. Separate tolerances:
        tau_lambda = c_neg*eps_mach*max(|lambda1|, eps_scale)
        tau_det    = c_neg*eps_mach*max(a*b, c^2, eps_scale^2)
    with ``eps_scale = eps_g_abs^2``. ``lambda1`` uses ``tau_lambda`` and
    ``det`` uses ``tau_det``; the two tolerances are never mixed.
    """
    gD = as64(gD)
    gI = as64(gI)
    nD, _ = stable_norm(gD)
    nI, _ = stable_norm(gI)
    G_ref = max(float(nD.item()), float(nI.item()), float(eps_g_abs))
    ghd = gD / G_ref
    ghi = gI / G_ref

    at = float(torch.sum(ghd * ghd).item())
    bt = float(torch.sum(ghi * ghi).item())
    ct = math.fsum((ghd * ghi).tolist())
    det_t = at * bt - ct * ct

    lam1_t = (at + bt) / 2.0 + math.sqrt(((at - bt) / 2.0) ** 2 + ct * ct)
    eps_scale = eps_g_abs ** 2
    eps_scale_t = eps_scale / (G_ref ** 2)

    tau_lam_t = c_neg * EPS64 * max(abs(lam1_t), eps_scale_t)
    tau_det_t = c_neg * EPS64 * max(at * bt, ct * ct, eps_scale_t ** 2)

    flags = {
        "lambda_anomaly": False,
        "lambda_clamped": False,
        "det_anomaly": False,
        "det_clamped": False,
        "precision_insufficient": False,
    }

    lam1 = lam1_t
    if lam1 < -tau_lam_t:
        flags["lambda_anomaly"] = True
    elif lam1 < 0.0:
        lam1 = 0.0
        flags["lambda_clamped"] = True

    det = det_t
    if det < -tau_det_t:
        flags["det_anomaly"] = True
    elif det < 0.0:
        det = 0.0
        flags["det_clamped"] = True

    lam2_gram_t = None
    s_min_gram_t = None
    if lam1 > eps_scale_t and lam1 > 0.0:
        lam2 = det / lam1
        if lam2 < 0.0:
            lam2 = 0.0
        lam2_gram_t = lam2
        s_min_gram_t = math.sqrt(lam2)

    return {
        "nD": float(nD.item()),
        "nI": float(nI.item()),
        "G_ref": G_ref,
        "eps_scale": eps_scale,
        "eps_scale_t": eps_scale_t,
        "a_t": at,
        "b_t": bt,
        "c_t": ct,
        "det_t": det_t,
        "lam1_t": lam1_t,
        "lam2_gram_t": lam2_gram_t,
        "s_min_gram_t": s_min_gram_t,
        "tau_lam_t": tau_lam_t,
        "tau_det_t": tau_det_t,
        # recovered original-unit values (for reporting only)
        "a": at * G_ref ** 2,
        "b": bt * G_ref ** 2,
        "c": ct * G_ref ** 2,
        "det": det_t * G_ref ** 4,
        "lam1": lam1 * G_ref ** 2,
        "flags": flags,
    }


def svd_classify(
    gD,
    gI,
    *,
    eps_g_abs: float = 1e-12,
    tau_rank: float = 1e-8,
    tau_floor: float = 10.0 * EPS64,
    tau_consistency: float = 1e-6,
    c_neg: float = 100.0,
) -> Dict:
    """SVD/QR-primary classification per v3.14.

    ``s_max, s_min`` are singular values of ``A=[gD, gI]`` (scaled space,
    rescaled back to ``||g||`` units). ``r = s_min/s_max`` with no extra eps.
    Flags are independent:
        absolute_near_rank_deficient = (s_min <= eps_g_abs)
        ratio_near_rank_deficient    = (r <= tau_rank)
        near_rank_deficient          = absolute or ratio
        precision_floor_flag         = (r < tau_floor)
        rank_deficient_below_precision_floor = precision_floor_flag only
    """
    gD = as64(gD)
    gI = as64(gI)
    nD, _ = stable_norm(gD)
    nI, _ = stable_norm(gI)
    nDf = float(nD.item())
    nIf = float(nI.item())
    G_ref = max(nDf, nIf, float(eps_g_abs))

    ghd = gD / G_ref
    ghi = gI / G_ref
    A = torch.stack([ghd, ghi], dim=0)  # (2, P)
    s_t = torch.linalg.svdvals(A)  # descending
    s_max_t = float(s_t[0].item()) if s_t.numel() > 0 else 0.0
    s_min_t = float(s_t[1].item()) if s_t.numel() > 1 else 0.0
    s_max = G_ref * s_max_t
    s_min = G_ref * s_min_t

    sum_sq = nDf * nDf + nIf * nIf
    precheck = {
        "sum_norm": math.sqrt(sum_sq) if sum_sq > 0 else 0.0,
        "sum_le_eps": math.sqrt(sum_sq) <= eps_g_abs if sum_sq > 0 else True,
        "max_gt_eps": max(nDf, nIf) > eps_g_abs,
    }

    out = {
        "nD": nDf,
        "nI": nIf,
        "G_ref": G_ref,
        "s_max": s_max,
        "s_min": s_min,
        "s_max_scaled": s_max_t,
        "s_min_scaled": s_min_t,
        "precheck": precheck,
        "near_zero": bool(s_max <= eps_g_abs),
        "absolute_near_rank_deficient": False,
        "ratio_near_rank_deficient": False,
        "near_rank_deficient": False,
        "precision_floor_flag": False,
        "rank_deficient_below_precision_floor": False,
        "r": None,
        "classification": "near_zero",
        "gram": None,
        "gram_svd_inconsistent": False,
        "flags": {},
    }

    if out["near_zero"]:
        out["gram"] = scaled_gram(gD, gI, eps_g_abs=eps_g_abs, c_neg=c_neg)
        return out

    r = s_min / s_max
    out["r"] = r
    abs_near = s_min <= eps_g_abs
    ratio_near = r <= tau_rank
    precision_floor = r < tau_floor
    out["absolute_near_rank_deficient"] = bool(abs_near)
    out["ratio_near_rank_deficient"] = bool(ratio_near)
    out["near_rank_deficient"] = bool(abs_near or ratio_near)
    out["precision_floor_flag"] = bool(precision_floor)
    out["rank_deficient_below_precision_floor"] = bool(precision_floor)
    out["classification"] = (
        "near_rank_deficient" if out["near_rank_deficient"] else "well_conditioned"
    )

    gram = scaled_gram(gD, gI, eps_g_abs=eps_g_abs, c_neg=c_neg)
    out["gram"] = gram
    if gram["s_min_gram_t"] is not None:
        inconsistent = abs(gram["s_min_gram_t"] - s_min_t) > tau_consistency * max(
            s_max_t, eps_g_abs
        )
        out["gram_svd_inconsistent"] = bool(inconsistent)
    out["flags"] = {
        "gram_negative_eigenvalue_anomaly": bool(
            gram["flags"]["lambda_anomaly"] or gram["flags"]["det_anomaly"]
        ),
        "gram_clamped": bool(
            gram["flags"]["lambda_clamped"] or gram["flags"]["det_clamped"]
        ),
        "rank_deficient_below_precision_floor": out[
            "rank_deficient_below_precision_floor"
        ],
    }
    return out
