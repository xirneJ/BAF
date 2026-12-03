"""P0 input-feature builders for the frozen input plan v1.8.1 (approved P0-B3).

All primary gradient inputs are the **weighted AlphaFlow gradients**

    L_D = (1/B) sum_i w_i * l_i^TFM,   L_I = (1/B) sum_i w_i * l_i^TC,
    g_D = grad_theta L_D,              g_I = grad_theta L_I,

with stop-gradient weights ``w_i``.  Unweighted gradients are not part of the
primary feature blocks; callers that need diagnostics can pass them separately
to P0 analysis code.

Design rules
------------
- Pure functions: no optimizer/parameter/state mutation, no training.
- All thresholds are explicit ``FeatureThresholds`` values (provisional).
- Undefined values are set to 0 and accompanied by 0/1 masks.
- No value is allowed to become NaN/Inf through division; use masks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import torch

EPS64 = torch.finfo(torch.float64).eps


@dataclass(frozen=True)
class FeatureThresholds:
    """Provisional thresholds; server P0 must calibrate them before freezing."""

    eps_g_abs: float = 1e-12
    eps_g_rel: float = 1e-8
    tau_rank: float = 1e-8
    tau_floor: float = 10.0 * EPS64
    tau_consistency: float = 1e-6
    eps_u_abs: float = 1e-12
    eps_d_abs: float = 1e-12
    eps_m_abs: float = 1e-12
    eps_v_abs: float = 1e-12
    eps_sat_abs: float = 1e-12
    eps_v_infl_abs: float = 1e-12
    eps_theta_abs: float = 1e-12
    eps_sp: float = 1e-12
    eps_loss_abs: float = 1e-12
    alpha_ema: float = 0.99


@dataclass
class LayerInput:
    """Per-parameter-tensor inputs. ``gD``/``gI`` must be weighted gradients."""

    name: str
    gD: torch.Tensor
    gI: torch.Tensor
    m: Optional[torch.Tensor] = None
    v: Optional[torch.Tensor] = None
    theta: Optional[torch.Tensor] = None
    step: Optional[Union[float, torch.Tensor]] = None
    layer_type: str = "other"
    depth_ratio: float = 0.0


@dataclass
class FeatureBlock:
    per_element: torch.Tensor
    names: List[str]
    masks: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FeatureBundle:
    blocks: Dict[str, FeatureBlock]
    info: Dict[str, Any] = field(default_factory=dict)

    @property
    def dims(self) -> Dict[str, int]:
        return {name: block.per_element.shape[1] for name, block in self.blocks.items()}

    def concat(self, groups: Optional[Sequence[str]] = None) -> torch.Tensor:
        keys = list(groups) if groups is not None else list(self.blocks)
        if not keys:
            raise ValueError("at least one feature group is required")
        return torch.cat([self.blocks[key].per_element for key in keys], dim=1)

    def names_concat(self, groups: Optional[Sequence[str]] = None) -> List[str]:
        keys = list(groups) if groups is not None else list(self.blocks)
        out: List[str] = []
        for key in keys:
            out.extend(f"{key}:{name}" for name in self.blocks[key].names)
        return out


# ---------------------------------------------------------------------------
# basic helpers
# ---------------------------------------------------------------------------
def _to64(x) -> torch.Tensor:
    tensor = torch.as_tensor(x, dtype=torch.float64)
    return tensor.detach().reshape(-1)


def _stable_norm(x: torch.Tensor) -> torch.Tensor:
    x = _to64(x)
    if x.numel() == 0:
        return torch.zeros((), dtype=torch.float64)
    amax = torch.max(torch.abs(x))
    if not torch.isfinite(amax) or amax.item() == 0:
        return torch.zeros((), dtype=torch.float64)
    y = x / amax
    return amax * torch.sqrt(torch.sum(y * y))


def _rms(x: torch.Tensor) -> torch.Tensor:
    x = _to64(x)
    if x.numel() == 0:
        return torch.zeros((), dtype=torch.float64)
    return torch.sqrt(torch.mean(x * x))


def _concat(layers: Sequence[LayerInput], attr: str) -> Optional[torch.Tensor]:
    values = [getattr(layer, attr) for layer in layers]
    if any(v is None for v in values):
        return None
    return torch.cat([_to64(v) for v in values], dim=0)


def _num_params(layers: Sequence[LayerInput]) -> int:
    return int(sum(_to64(layer.gD).numel() for layer in layers))


def _broadcast(value: Any, n: int, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        t = torch.as_tensor(value, dtype=torch.float64, device=device).reshape(-1)
        if t.numel() == 1:
            return t.expand(n).clone()
        if t.numel() != n:
            raise ValueError(f"cannot broadcast {t.numel()} values to {n}")
        return t
    return torch.full((n,), float(value), dtype=torch.float64, device=device)


def _safe_ratio(num: torch.Tensor, den: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(torch.as_tensor(num, dtype=torch.float64))
    if bool(mask):
        out = torch.as_tensor(num, dtype=torch.float64) / torch.as_tensor(den, dtype=torch.float64)
    return out


def _defined_flags(norm: torch.Tensor, thresholds: FeatureThresholds, ref: Optional[torch.Tensor] = None) -> bool:
    if not bool(torch.isfinite(norm)):
        return False
    if ref is None:
        ref = norm
    return bool(norm > thresholds.eps_g_abs and norm > thresholds.eps_g_rel * ref)


def _gradient_pair_validity(
    gD: torch.Tensor,
    gI: torch.Tensor,
    thresholds: FeatureThresholds,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool, bool]:
    """Reuse the exact global ``mask_global_D/I`` validity formula.

    This does not alter ``_layer_domain`` or ``_geometry``; it is used only
    where a whole gradient-pair validity decision is required (EMA observations).
    """
    gD = _to64(gD)
    gI = _to64(gI)
    finite_D = bool(torch.isfinite(gD).all())
    finite_I = bool(torch.isfinite(gI).all())
    nD = _stable_norm(gD)
    nI = _stable_norm(gI)
    ref = torch.maximum(
        torch.maximum(nD, nI),
        torch.tensor(thresholds.eps_g_abs, dtype=torch.float64),
    )
    defined_D = bool(finite_D and _defined_flags(nD, thresholds, ref))
    defined_I = bool(finite_I and _defined_flags(nI, thresholds, ref))
    return nD, nI, ref, defined_D, defined_I


def _ema_observation_is_valid(
    gD: torch.Tensor,
    gI: torch.Tensor,
    thresholds: FeatureThresholds,
) -> bool:
    _, _, _, defined_D, defined_I = _gradient_pair_validity(gD, gI, thresholds)
    return bool(defined_D and defined_I)


def _global_domain(layers: Sequence[LayerInput], thresholds: FeatureThresholds) -> Dict[str, Any]:
    gD = _concat(layers, "gD")
    gI = _concat(layers, "gI")
    nD = _stable_norm(gD)
    nI = _stable_norm(gI)
    ref = torch.maximum(torch.maximum(nD, nI), torch.tensor(thresholds.eps_g_abs, dtype=torch.float64))
    return {
        "nD": nD,
        "nI": nI,
        "ref": ref,
        "defined_D": _defined_flags(nD, thresholds, ref),
        "defined_I": _defined_flags(nI, thresholds, ref),
        "geom": _defined_flags(nD, thresholds, ref) and _defined_flags(nI, thresholds, ref),
    }


def _layer_domain(layer: LayerInput, thresholds: FeatureThresholds) -> Dict[str, Any]:
    gD = _to64(layer.gD)
    gI = _to64(layer.gI)
    nD = _stable_norm(gD)
    nI = _stable_norm(gI)
    ref = torch.maximum(torch.maximum(nD, nI), torch.tensor(thresholds.eps_g_abs, dtype=torch.float64))
    return {
        "nD": nD,
        "nI": nI,
        "ref": ref,
        "defined_D": _defined_flags(nD, thresholds, ref),
        "defined_I": _defined_flags(nI, thresholds, ref),
        "geom": _defined_flags(nD, thresholds, ref) and _defined_flags(nI, thresholds, ref),
    }


# ---------------------------------------------------------------------------
# B: base features
# ---------------------------------------------------------------------------
BASE_NAMES = [
    "gD_normed",
    "gI_normed",
    "log_rms_D_over_sref",
    "log_rms_I_over_sref",
    "progress",
    "lr_ratio",
    "mask_global_D",
    "mask_global_I",
]


def build_base_features(
    layers: Sequence[LayerInput],
    *,
    s_ref_D: float,
    s_ref_I: float,
    progress: float,
    lr_ratio: float,
    thresholds: FeatureThresholds = FeatureThresholds(),
) -> FeatureBlock:
    """B: 8 per-parameter features; weighted g_D/g_I are the primary inputs."""
    device = _to64(layers[0].gD).device
    domain = _global_domain(layers, thresholds)
    sref_invalid_D = not (s_ref_D > 0 and torch.isfinite(torch.tensor(s_ref_D, dtype=torch.float64)))
    sref_invalid_I = not (s_ref_I > 0 and torch.isfinite(torch.tensor(s_ref_I, dtype=torch.float64)))

    cols: List[torch.Tensor] = []
    names = list(BASE_NAMES)
    for layer in layers:
        gD = _to64(layer.gD)
        gI = _to64(layer.gI)
        rD = _rms(gD)
        rI = _rms(gI)
        valid_D = bool(torch.isfinite(rD) and rD > thresholds.eps_g_abs)
        valid_I = bool(torch.isfinite(rI) and rI > thresholds.eps_g_abs)
        gDn = gD / (rD + thresholds.eps_g_abs) if valid_D else torch.zeros_like(gD)
        gIn = gI / (rI + thresholds.eps_g_abs) if valid_I else torch.zeros_like(gI)
        gDn = torch.nan_to_num(gDn, nan=0.0, posinf=0.0, neginf=0.0)
        gIn = torch.nan_to_num(gIn, nan=0.0, posinf=0.0, neginf=0.0)
        logD = torch.zeros((), dtype=torch.float64) if sref_invalid_D else torch.log1p(rD / float(s_ref_D))
        logI = torch.zeros((), dtype=torch.float64) if sref_invalid_I else torch.log1p(rI / float(s_ref_I))
        if not domain["defined_D"]:
            gDn = torch.zeros_like(gDn)
            logD = torch.zeros((), dtype=torch.float64)
        if not domain["defined_I"]:
            gIn = torch.zeros_like(gIn)
            logI = torch.zeros((), dtype=torch.float64)
        n = gD.numel()
        cols.append(
            torch.stack(
                [
                    gDn,
                    gIn,
                    _broadcast(logD, n, device),
                    _broadcast(logI, n, device),
                    _broadcast(progress, n, device),
                    _broadcast(lr_ratio, n, device),
                    _broadcast(float(domain["defined_D"]), n, device),
                    _broadcast(float(domain["defined_I"]), n, device),
                ],
                dim=1,
            )
        )
    feats = torch.cat(cols, dim=0) if cols else torch.zeros((_num_params(layers), 8), dtype=torch.float64)
    return FeatureBlock(
        per_element=feats,
        names=names,
        masks={
            "mask_global_D": domain["defined_D"],
            "mask_global_I": domain["defined_I"],
            "sref_invalid_D": sref_invalid_D,
            "sref_invalid_I": sref_invalid_I,
        },
    )


# ---------------------------------------------------------------------------
# IN1: raw gradient / linear combinations / signs / layer stats
# ---------------------------------------------------------------------------
IN1_NAMES = [
    "gD_raw",
    "gI_raw",
    "g0",
    "gD_minus_gI",
    "sign_gD",
    "sign_gI",
    "sign_prod",
    "elementwise_prod",
    "abs_diff",
    "mask_finite",
    "layer_mean_gD",
    "layer_std_gD",
    "layer_max_gD",
    "layer_rms_gD",
    "layer_sparsity_gD",
    "layer_q10_gD",
    "layer_q50_gD",
    "layer_q90_gD",
    "mask_layer_D",
]


def _quantiles(values: torch.Tensor) -> List[torch.Tensor]:
    if values.numel() == 0:
        z = torch.zeros((), dtype=torch.float64)
        return [z, z, z]
    vals = values[torch.isfinite(values)]
    if vals.numel() == 0:
        z = torch.zeros((), dtype=torch.float64)
        return [z, z, z]
    q = torch.quantile(vals, torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64), interpolation="linear")
    return [q[0], q[1], q[2]]


def build_in1_features(
    layers: Sequence[LayerInput],
    thresholds: FeatureThresholds = FeatureThresholds(),
) -> FeatureBlock:
    device = _to64(layers[0].gD).device
    blocks: List[torch.Tensor] = []
    mask_rates: List[float] = []
    for layer in layers:
        gD = _to64(layer.gD)
        gI = _to64(layer.gI)
        finite = torch.isfinite(gD) & torch.isfinite(gI)
        gDf = torch.nan_to_num(gD, nan=0.0, posinf=0.0, neginf=0.0)
        gIf = torch.nan_to_num(gI, nan=0.0, posinf=0.0, neginf=0.0)
        prod = gDf * gIf
        elem = [
            gDf,
            gIf,
            gDf + gIf,
            gDf - gIf,
            torch.sign(gDf),
            torch.sign(gIf),
            torch.sign(gDf) * torch.sign(gIf),
            prod,
            torch.abs(gDf - gIf),
            finite.to(torch.float64),
        ]
        dom = _layer_domain(layer, thresholds)
        vals = gDf[torch.isfinite(gDf)]
        if vals.numel():
            mean = vals.mean()
            std = vals.std(unbiased=False)
            maxv = vals.max()
            rms = torch.sqrt(torch.mean(vals * vals))
            sparsity = (torch.abs(vals) <= thresholds.eps_sp).to(torch.float64).mean()
        else:
            z = torch.zeros((), dtype=torch.float64)
            mean = std = maxv = rms = sparsity = z
        q10, q50, q90 = _quantiles(gDf)
        if not dom["defined_D"]:
            z = torch.zeros((), dtype=torch.float64)
            mean = std = maxv = rms = sparsity = z
            q10 = q50 = q90 = z
        n = gD.numel()
        layer_vals = [
            _broadcast(mean, n, device),
            _broadcast(std, n, device),
            _broadcast(maxv, n, device),
            _broadcast(rms, n, device),
            _broadcast(sparsity, n, device),
            _broadcast(q10, n, device),
            _broadcast(q50, n, device),
            _broadcast(q90, n, device),
            _broadcast(float(dom["defined_D"]), n, device),
        ]
        blocks.append(torch.stack(elem + layer_vals, dim=1))
        mask_rates.append(float(dom["defined_D"]))
    feats = torch.cat(blocks, dim=0) if blocks else torch.zeros((_num_params(layers), len(IN1_NAMES)), dtype=torch.float64)
    return FeatureBlock(per_element=feats, names=list(IN1_NAMES), masks={"layer_defined_rate": mask_rates})


# ---------------------------------------------------------------------------
# IN2: gradient geometry (scaled Gram; separate masks)
# ---------------------------------------------------------------------------
IN2_GLOBAL_NAMES = [
    "cos",
    "sin_theta",
    "orth",
    "orth_lin",
    "conf_signed",
    "conf_intensity",
    "align_intensity",
    "norm_ratio",
    "norm_fraction_D",
    "nD_over_n0",
    "alpha",
    "rho_perp",
    "r_eff",
    "r_eff_alt",
    "log1p_cond_A",
    "log1p_cond_G",
    "cos_principal_gD",
    "cos_principal_gI",
    "mask_geom",
    "mask_effrank",
    "mask_cond",
    "mask_alpha",
    "mask_rho_perp",
    "EMA_conf",
    "EMA_cos",
]
IN2_LAYER_NAMES = ["cos_l", "orth_l", "conf_l", "rho_perp_l", "mask_geom_l"]
IN2_AGG_NAMES = [
    "layer_cos_mean",
    "layer_cos_std",
    "layer_cos_min",
    "layer_cos_max",
    "layer_conf_mean",
    "layer_conf_std",
    "layer_rho_mean",
    "layer_rho_std",
    "valid_layer_fraction",
]
IN2_NAMES = IN2_GLOBAL_NAMES + IN2_LAYER_NAMES + IN2_AGG_NAMES


def _geometry(gD: torch.Tensor, gI: torch.Tensor, thresholds: FeatureThresholds) -> Dict[str, Any]:
    gD = _to64(gD)
    gI = _to64(gI)
    nD = _stable_norm(gD)
    nI = _stable_norm(gI)
    G_ref = torch.maximum(torch.maximum(nD, nI), torch.tensor(thresholds.eps_g_abs, dtype=torch.float64))
    defined_D = _defined_flags(nD, thresholds, G_ref)
    defined_I = _defined_flags(nI, thresholds, G_ref)
    geom = defined_D and defined_I
    out: Dict[str, Any] = {
        "nD": nD,
        "nI": nI,
        "cos": torch.zeros((), dtype=torch.float64),
        "sin_theta": torch.zeros((), dtype=torch.float64),
        "orth": torch.zeros((), dtype=torch.float64),
        "orth_lin": torch.zeros((), dtype=torch.float64),
        "conf_signed": torch.zeros((), dtype=torch.float64),
        "conf_intensity": torch.zeros((), dtype=torch.float64),
        "align_intensity": torch.zeros((), dtype=torch.float64),
        "norm_ratio": torch.zeros((), dtype=torch.float64),
        "norm_fraction_D": torch.zeros((), dtype=torch.float64),
        "nD_over_n0": torch.zeros((), dtype=torch.float64),
        "alpha": torch.zeros((), dtype=torch.float64),
        "rho_perp": torch.zeros((), dtype=torch.float64),
        "r_eff": torch.zeros((), dtype=torch.float64),
        "r_eff_alt": torch.zeros((), dtype=torch.float64),
        "log1p_cond_A": torch.zeros((), dtype=torch.float64),
        "log1p_cond_G": torch.zeros((), dtype=torch.float64),
        "cos_principal_gD": torch.zeros((), dtype=torch.float64),
        "cos_principal_gI": torch.zeros((), dtype=torch.float64),
        "mask_geom": torch.zeros((), dtype=torch.float64),
        "mask_gram": torch.zeros((), dtype=torch.float64),
        "mask_effrank": torch.zeros((), dtype=torch.float64),
        "mask_cond": torch.zeros((), dtype=torch.float64),
        "mask_alpha": torch.zeros((), dtype=torch.float64),
        "mask_rho_perp": torch.zeros((), dtype=torch.float64),
    }
    if not geom:
        return out

    ghd = gD / G_ref
    ghi = gI / G_ref
    a_hat = torch.sum(ghd * ghd)
    b_hat = torch.sum(ghi * ghi)
    c_hat = torch.sum(ghd * ghi)
    det_hat = a_hat * b_hat - c_hat * c_hat
    lam1_hat = (a_hat + b_hat) / 2.0 + torch.sqrt(((a_hat - b_hat) / 2.0) ** 2 + c_hat * c_hat)
    lam2_hat = det_hat / lam1_hat if bool(lam1_hat > 0) else torch.zeros((), dtype=torch.float64)
    lam2_hat = torch.clamp(lam2_hat, min=0.0)
    # SVD/QR is the primary classification source (v1.8.1).  The Gram matrix
    # remains auxiliary for effective-rank and principal-direction quantities.
    svd_vals = torch.linalg.svdvals(torch.stack([ghd, ghi], dim=0))
    s_max_hat = svd_vals[0] if svd_vals.numel() else torch.zeros((), dtype=torch.float64)
    s_min_hat = svd_vals[-1] if svd_vals.numel() else torch.zeros((), dtype=torch.float64)

    cos = torch.clamp(c_hat / (nD * nI / (G_ref * G_ref) + EPS64), -1.0, 1.0)
    sin_theta = torch.sqrt(torch.clamp(1.0 - cos * cos, min=0.0))
    out.update(
        cos=cos,
        sin_theta=sin_theta,
        orth=sin_theta,
        orth_lin=1.0 - torch.abs(cos),
        conf_signed=cos,
        conf_intensity=torch.clamp(-cos, min=0.0),
        align_intensity=torch.clamp(cos, min=0.0),
        norm_ratio=nD / nI if bool(defined_I) else torch.zeros((), dtype=torch.float64),
        norm_fraction_D=nD / (nD + nI),
        r_eff=(lam1_hat + lam2_hat) ** 2 / (lam1_hat * lam1_hat + lam2_hat * lam2_hat),
        r_eff_alt=lam1_hat * lam1_hat / (lam1_hat * lam1_hat + lam2_hat * lam2_hat),
    )

    # masks, each with independent semantics
    mask_geom = True
    mask_gram = bool(
        mask_geom
        and bool(torch.isfinite(lam1_hat))
        and bool(torch.isfinite(lam2_hat))
        and bool(lam1_hat >= 0)
        and bool(lam2_hat >= 0)
        and bool(s_max_hat > 0)
    )
    mask_effrank = bool(mask_gram and bool(lam1_hat * lam1_hat + lam2_hat * lam2_hat > 0))
    r = s_min_hat / s_max_hat if bool(s_max_hat > 0) else torch.zeros((), dtype=torch.float64)
    precision_floor = bool(r < thresholds.tau_floor)
    absolute_sv_cut_hat = thresholds.eps_g_abs / float(G_ref)
    mask_cond = bool(
        mask_gram
        and bool(s_min_hat > absolute_sv_cut_hat)
        and bool(r > thresholds.tau_rank)
        and not precision_floor
    )
    if mask_cond:
        cond_A = s_max_hat / s_min_hat
        cond_G = (s_max_hat / s_min_hat) ** 2
        out["log1p_cond_A"] = torch.log1p(cond_A)
        out["log1p_cond_G"] = torch.log1p(cond_G)

    # principal direction in parameter space
    gram = torch.stack([torch.stack([a_hat, c_hat]), torch.stack([c_hat, b_hat])])
    _, evecs = torch.linalg.eigh(gram)
    e = evecs[:, -1]
    if bool(e[0] < 0) or (bool(torch.abs(e[0]) <= EPS64) and bool(e[1] < 0)):
        e = -e
    v = e[0] * gD + e[1] * gI
    nv = _stable_norm(v)
    if bool(nv > 0):
        out["cos_principal_gD"] = torch.clamp(torch.dot(v, gD) / (nv * nD), -1.0, 1.0)
        out["cos_principal_gI"] = torch.clamp(torch.dot(v, gI) / (nv * nI), -1.0, 1.0)

    # decomposition
    mask_alpha = bool(defined_D and a_hat > 0)
    mask_rho = bool(defined_D and defined_I and a_hat > 0 and b_hat > 0)
    if mask_alpha:
        alpha = c_hat / a_hat
        out["alpha"] = alpha
        if mask_rho:
            resid = ghi - alpha * ghd
            out["rho_perp"] = _stable_norm(resid) / _stable_norm(ghi)
    out.update(
        mask_geom=torch.tensor(float(mask_geom), dtype=torch.float64),
        mask_gram=torch.tensor(float(mask_gram), dtype=torch.float64),
        mask_effrank=torch.tensor(float(mask_effrank), dtype=torch.float64),
        mask_cond=torch.tensor(float(mask_cond), dtype=torch.float64),
        mask_alpha=torch.tensor(float(mask_alpha), dtype=torch.float64),
        mask_rho_perp=torch.tensor(float(mask_rho), dtype=torch.float64),
    )
    return out


def build_in2_features(
    layers: Sequence[LayerInput],
    thresholds: FeatureThresholds = FeatureThresholds(),
    history_state: Optional["HistoryState"] = None,
) -> FeatureBlock:
    device = _to64(layers[0].gD).device
    gD_all = _concat(layers, "gD")
    gI_all = _concat(layers, "gI")
    global_geo = _geometry(gD_all, gI_all, thresholds)
    n0 = _stable_norm(gD_all + gI_all)
    if bool(n0 > thresholds.eps_g_abs):
        global_geo["nD_over_n0"] = global_geo["nD"] / n0

    layer_vals: List[Dict[str, Any]] = []
    cos_vals: List[torch.Tensor] = []
    conf_vals: List[torch.Tensor] = []
    rho_vals: List[torch.Tensor] = []
    for layer in layers:
        geo = _geometry(_to64(layer.gD), _to64(layer.gI), thresholds)
        layer_vals.append(geo)
        if bool(geo["mask_geom"]):
            cos_vals.append(geo["cos"])
            conf_vals.append(geo["conf_intensity"])
            if bool(geo["mask_rho_perp"]):
                rho_vals.append(geo["rho_perp"])

    def _stack(vals: List[torch.Tensor]) -> torch.Tensor:
        return torch.stack(vals) if vals else torch.zeros((0,), dtype=torch.float64)

    cos_t = _stack(cos_vals)
    conf_t = _stack(conf_vals)
    rho_t = _stack(rho_vals)
    agg = [
        cos_t.mean() if cos_t.numel() else torch.zeros((), dtype=torch.float64),
        cos_t.std(unbiased=False) if cos_t.numel() else torch.zeros((), dtype=torch.float64),
        cos_t.min() if cos_t.numel() else torch.zeros((), dtype=torch.float64),
        cos_t.max() if cos_t.numel() else torch.zeros((), dtype=torch.float64),
        conf_t.mean() if conf_t.numel() else torch.zeros((), dtype=torch.float64),
        conf_t.std(unbiased=False) if conf_t.numel() else torch.zeros((), dtype=torch.float64),
        rho_t.mean() if rho_t.numel() else torch.zeros((), dtype=torch.float64),
        rho_t.std(unbiased=False) if rho_t.numel() else torch.zeros((), dtype=torch.float64),
        (cos_t.numel() / max(len(layers), 1)),
    ]

    global_cols = [global_geo[name] for name in IN2_GLOBAL_NAMES if name not in ("EMA_conf", "EMA_cos")]
    ema_available = bool(
        history_state is not None and getattr(history_state, "ema_observations", 0) > 0
    )
    ema_conf = torch.tensor(
        float(history_state.ema_conf) if ema_available else 0.0, dtype=torch.float64
    )
    ema_cos = torch.tensor(
        float(history_state.ema_cos) if ema_available else 0.0, dtype=torch.float64
    )
    global_cols.extend([ema_conf, ema_cos])
    blocks: List[torch.Tensor] = []
    for layer, geo in zip(layers, layer_vals):
        n = _to64(layer.gD).numel()
        local = [
            _broadcast(geo["cos"], n, device),
            _broadcast(geo["orth"], n, device),
            _broadcast(geo["conf_intensity"], n, device),
            _broadcast(geo["rho_perp"], n, device),
            _broadcast(geo["mask_geom"], n, device),
        ]
        blocks.append(
            torch.stack(
                [_broadcast(v, n, device) for v in global_cols]
                + local
                + [_broadcast(v, n, device) for v in agg],
                dim=1,
            )
        )
    feats = torch.cat(blocks, dim=0) if blocks else torch.zeros((_num_params(layers), len(IN2_NAMES)), dtype=torch.float64)
    return FeatureBlock(
        per_element=feats,
        names=list(IN2_NAMES),
        masks={
            "mask_gram_global": bool(global_geo["mask_gram"]),
            "mask_gram_layers": [bool(geo["mask_gram"]) for geo in layer_vals],
            "EMA_conf_available": ema_available,
            "EMA_cos_available": ema_available,
        },
    )


# ---------------------------------------------------------------------------
# IN3: loss / objective / AlphaFlow batch statistics (global broadcast)
# ---------------------------------------------------------------------------
IN3_NAMES = [
    "L_D",
    "L_I",
    "L_total",
    "L_I_over_L_D",
    "ema_L_D",
    "ema_L_I",
    "delta_L_D",
    "delta_L_I",
    "trajectory_FM_mean",
    "trajectory_TC_mean",
    "per_sample_loss_mean",
    "per_sample_loss_std",
    "per_sample_loss_q10",
    "per_sample_loss_q90",
    "positive_lp_fraction",
    "mean_t",
    "std_t",
    "mean_r",
    "std_r",
    "mean_s",
    "std_s",
    "mean_dt",
    "mean_alpha",
]


def _float_or_zero(values: Mapping[str, Any], key: str) -> float:
    value = values.get(key, 0.0)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return value if torch.isfinite(torch.tensor(value, dtype=torch.float64)) else 0.0


def build_in3_features(
    layers: Sequence[LayerInput],
    *,
    loss_stats: Optional[Mapping[str, Any]] = None,
    batch_stats: Optional[Mapping[str, Any]] = None,
    alphaflow_stats: Optional[Mapping[str, Any]] = None,
    per_sample_loss: Optional[torch.Tensor] = None,
    thresholds: FeatureThresholds = FeatureThresholds(),
) -> FeatureBlock:
    """IN3 features under the v1.8.2 local definitions.

    Source contract:
    - scalar loss/trajectory values are supplied by the loss module through
      ``loss_stats`` / ``batch_stats`` / ``alphaflow_stats``;
    - ``L_I/L_D`` is computed only when both values come from the same mapping
      and ``|L_D| > eps_loss_abs``; precomputed ratios are ignored;
    - ``positive_lp_fraction`` is disabled: always 0 and availability false;
    - when ``per_sample_loss`` is supplied it must be one-dimensional ``[B]``;
      only finite samples are used; no fallback occurs if none are valid;
    - when ``per_sample_loss`` is None, existing precomputed per-sample
      statistics may be used as before.
    """
    n = _num_params(layers)
    device = _to64(layers[0].gD).device
    loss_stats = dict(loss_stats or {})
    batch_stats = dict(batch_stats or {})
    alphaflow_stats = dict(alphaflow_stats or {})
    availability: Dict[str, bool] = {}

    def _available_value(mapping: Mapping[str, Any], key: str) -> Optional[float]:
        if key not in mapping or mapping[key] is None:
            return None
        try:
            value = float(mapping[key])
        except (TypeError, ValueError):
            return None
        if not bool(torch.isfinite(torch.tensor(value, dtype=torch.float64))):
            return None
        return value

    def _pick(key: str) -> float:
        value = _available_value(loss_stats, key)
        if value is None:
            value = _available_value(batch_stats, key)
        availability[key] = value is not None
        return 0.0 if value is None else value

    scalar_keys = [
        "L_total",
        "ema_L_D",
        "ema_L_I",
        "delta_L_D",
        "delta_L_I",
        "trajectory_FM_mean",
        "trajectory_TC_mean",
    ]
    per_sample_keys = [
        "per_sample_loss_mean",
        "per_sample_loss_std",
        "per_sample_loss_q10",
        "per_sample_loss_q90",
    ]
    values: Dict[str, float] = {key: _pick(key) for key in scalar_keys}

    # B4: L_I/L_D formula with absolute denominator.  Both operands must come
    # from the same mapping; precomputed ratios are ignored.
    pair: Optional[tuple[float, float]] = None
    for mapping in (loss_stats, batch_stats):
        l_d_candidate = _available_value(mapping, "L_D")
        l_i_candidate = _available_value(mapping, "L_I")
        if l_d_candidate is not None and l_i_candidate is not None:
            pair = (l_d_candidate, l_i_candidate)
            break
    if pair is not None:
        l_d, l_i = pair
        values["L_D"] = l_d
        values["L_I"] = l_i
        availability["L_D"] = True
        availability["L_I"] = True
        if abs(l_d) > thresholds.eps_loss_abs:
            values["L_I_over_L_D"] = l_i / abs(l_d)
            availability["L_I_over_L_D"] = True
        else:
            values["L_I_over_L_D"] = 0.0
            availability["L_I_over_L_D"] = False
    else:
        # No mapping has both operands; do not mix sources.
        values["L_D"] = 0.0
        values["L_I"] = 0.0
        values["L_I_over_L_D"] = 0.0
        availability["L_D"] = False
        availability["L_I"] = False
        availability["L_I_over_L_D"] = False

    # B2/B3: per-sample statistics.
    if per_sample_loss is not None:
        tensor = torch.as_tensor(per_sample_loss)
        if tensor.ndim != 1:
            raise ValueError("per_sample_loss must be one-dimensional [B]")
        sample = _to64(tensor)
        sample = sample[torch.isfinite(sample)]
        if sample.numel() > 0:
            values["per_sample_loss_mean"] = float(sample.mean().item())
            values["per_sample_loss_std"] = float(sample.std(unbiased=False).item())
            values["per_sample_loss_q10"] = float(
                torch.quantile(sample, 0.1, interpolation="linear").item()
            )
            values["per_sample_loss_q90"] = float(
                torch.quantile(sample, 0.9, interpolation="linear").item()
            )
            for key in per_sample_keys:
                availability[key] = True
            availability["per_sample_loss_computed"] = True
        else:
            for key in per_sample_keys:
                values[key] = 0.0
                availability[key] = False
            availability["per_sample_loss_computed"] = False
    else:
        for key in per_sample_keys:
            values[key] = _pick(key)

    # B1: positive_lp_fraction is intentionally disabled until its LP
    # definition is frozen.  No input source may enable it.
    values["positive_lp_fraction"] = 0.0
    availability["positive_lp_fraction"] = False

    alphaflow_keys = ["mean_t", "std_t", "mean_r", "std_r", "mean_s", "std_s", "mean_dt", "mean_alpha"]
    for key in alphaflow_keys:
        value = _available_value(alphaflow_stats, key)
        values[key] = 0.0 if value is None else value
        availability[key] = value is not None

    ordered = [
        values[key] for key in [
            "L_D",
            "L_I",
            "L_total",
            "L_I_over_L_D",
            "ema_L_D",
            "ema_L_I",
            "delta_L_D",
            "delta_L_I",
            "trajectory_FM_mean",
            "trajectory_TC_mean",
            "per_sample_loss_mean",
            "per_sample_loss_std",
            "per_sample_loss_q10",
            "per_sample_loss_q90",
            "positive_lp_fraction",
        ]
    ] + [values[key] for key in alphaflow_keys]
    feats = torch.stack([_broadcast(v, n, device) for v in ordered], dim=1)
    return FeatureBlock(
        per_element=feats,
        names=list(IN3_NAMES),
        masks={"IN3_availability": availability},
    )


# ---------------------------------------------------------------------------
# IN4: optimizer state and baseline/actual counterfactual directions
# ---------------------------------------------------------------------------
@dataclass
class BaselineDirections:
    u_base: List[torch.Tensor]
    d_base: List[torch.Tensor]
    g_clip: List[torch.Tensor]
    m_hat: List[torch.Tensor]
    v_hat: List[torch.Tensor]
    clip_scale: List[float]
    wd_direction: List[torch.Tensor]
    eps_adam: List[float]


IN4_PER_ELEMENT_NAMES = [
    "m_normed",
    "sqrt_v_normed",
    "u_base_normed",
    "sat",
    "v_infl",
    "mask_m_l",
    "mask_v_l",
    "mask_u_l",
    "mask_sat",
    "mask_v_infl",
]
IN4_GLOBAL_NAMES = [
    "norm_m",
    "norm_sqrt_v",
    "norm_u_base",
    "norm_d_base",
    "cos_gD_u",
    "cos_gI_u",
    "cos_g0_u",
    "cos_gD_d",
    "cos_gI_d",
    "trust_ratio",
    "wd_ratio",
    "clip_scale",
    "clip_flag",
    "m_over_v",
    "sat_mean",
    "sat_median",
    "sat_p90",
    "sat_max",
    "v_infl_mean",
    "v_infl_median",
    "v_infl_p90",
    "v_infl_max",
    "mask_u",
    "mask_d",
    "mask_trust",
    "mask_m_over_v",
]
IN4_LAYER_NAMES = ["trust_l", "cos_gD_u_l", "cos_gI_u_l", "clip_scale_l", "mask_u_l"]
IN4_NAMES = IN4_PER_ELEMENT_NAMES + IN4_GLOBAL_NAMES + IN4_LAYER_NAMES


def _clip_scales(
    g0_list: Sequence[torch.Tensor],
    clip_norm: Optional[float],
    clip_mode: str,
    device: torch.device,
) -> List[float]:
    if clip_norm is None:
        return [1.0] * len(g0_list)
    if clip_mode == "global":
        total_sq = torch.zeros((), dtype=torch.float64, device=device)
        for g in g0_list:
            total_sq = total_sq + torch.sum(_to64(g) * _to64(g))
        norm = torch.sqrt(total_sq)
        scale = torch.clamp(clip_norm / (norm + 1e-6), max=1.0)
        return [float(scale.item())] * len(g0_list)
    if clip_mode == "per_layer":
        out = []
        for g in g0_list:
            norm = _stable_norm(g)
            scale = torch.clamp(clip_norm / (norm + 1e-6), max=1.0)
            out.append(float(scale.item()))
        return out
    raise ValueError("clip_mode must be 'global' or 'per_layer'")


def _step_value(layer: LayerInput, index: int) -> int:
    del index
    if layer.step is None:
        raise ValueError(f"layer {layer.name!r} has no step value; cannot compute bias correction")
    if isinstance(layer.step, torch.Tensor):
        flat = layer.step.reshape(-1)
        if flat.numel() != 1:
            raise ValueError(
                f"layer {layer.name!r} step must be one scalar per parameter tensor; "
                f"got {flat.numel()} values"
            )
        return int(flat[0].item())
    return int(layer.step)


def _moments_and_direction(
    layers: Sequence[LayerInput],
    moment_inputs: Sequence[torch.Tensor],
    *,
    betas: Sequence[float],
    eps_values: Sequence[float],
    weight_decay: float,
    weight_decay_mode: str,
    device: torch.device,
) -> Dict[str, List[torch.Tensor]]:
    beta1, beta2 = float(betas[0]), float(betas[1])
    m_hat_list: List[torch.Tensor] = []
    v_hat_list: List[torch.Tensor] = []
    u_list: List[torch.Tensor] = []
    d_list: List[torch.Tensor] = []
    wd_list: List[torch.Tensor] = []
    for index, (layer, grad) in enumerate(zip(layers, moment_inputs)):
        if layer.m is None or layer.v is None:
            raise ValueError(f"layer {layer.name!r} is missing m/v state")
        theta = _to64(layer.theta) if layer.theta is not None else torch.zeros_like(grad)
        grad = _to64(grad)
        t_p = _step_value(layer, index)
        if t_p <= 0:
            raise ValueError(f"step t_p must be >=1 for bias correction, got {t_p}")
        bias1 = 1.0 - beta1 ** t_p
        bias2 = 1.0 - beta2 ** t_p
        m = beta1 * _to64(layer.m) + (1.0 - beta1) * grad
        v = beta2 * _to64(layer.v) + (1.0 - beta2) * grad * grad
        m_hat = m / bias1
        v_hat = v / bias2
        u = m_hat / (torch.sqrt(v_hat) + float(eps_values[index]))
        wd_vec = weight_decay * theta
        if weight_decay_mode == "decoupled":
            d = u + wd_vec
        elif weight_decay_mode == "coupled":
            d = u
        else:
            raise ValueError("weight_decay_mode must be 'decoupled' or 'coupled'")
        m_hat_list.append(m_hat)
        v_hat_list.append(v_hat)
        u_list.append(u)
        d_list.append(d)
        wd_list.append(wd_vec)
    return {"m_hat": m_hat_list, "v_hat": v_hat_list, "u": u_list, "d": d_list, "wd": wd_list}


def compute_baseline_directions(
    layers: Sequence[LayerInput],
    *,
    betas: Sequence[float] = (0.9, 0.95),
    eps: float = 1e-8,
    eps_per_layer: Optional[Sequence[float]] = None,
    weight_decay: float = 0.0,
    weight_decay_mode: str = "decoupled",
    clip_norm: Optional[float] = None,
    clip_mode: str = "global",
) -> BaselineDirections:
    """Counterfactual no-compensation reference; does not touch real state."""
    device = _to64(layers[0].gD).device
    eps_values = (
        [float(e) for e in eps_per_layer]
        if eps_per_layer is not None
        else [float(eps)] * len(layers)
    )
    if len(eps_values) != len(layers):
        raise ValueError("eps_per_layer must have one entry per layer")
    g0_list = [_to64(layer.gD) + _to64(layer.gI) for layer in layers]
    scales = _clip_scales(g0_list, clip_norm, clip_mode, device)
    g_clip = [g * scale for g, scale in zip(g0_list, scales)]
    moment_inputs = []
    for layer, g in zip(layers, g_clip):
        theta = _to64(layer.theta) if layer.theta is not None else torch.zeros_like(g)
        if weight_decay_mode == "coupled" and weight_decay != 0.0:
            moment_inputs.append(g + weight_decay * theta)
        else:
            moment_inputs.append(g)
    moments = _moments_and_direction(
        layers,
        moment_inputs,
        betas=betas,
        eps_values=eps_values,
        weight_decay=weight_decay,
        weight_decay_mode=weight_decay_mode,
        device=device,
    )
    return BaselineDirections(
        u_base=moments["u"],
        d_base=moments["d"],
        g_clip=g_clip,
        m_hat=moments["m_hat"],
        v_hat=moments["v_hat"],
        clip_scale=scales,
        wd_direction=moments["wd"],
        eps_adam=eps_values,
    )


def compute_actual_directions(
    layers: Sequence[LayerInput],
    delta_g: Sequence[torch.Tensor],
    *,
    betas: Sequence[float] = (0.9, 0.95),
    eps: float = 1e-8,
    eps_per_layer: Optional[Sequence[float]] = None,
    weight_decay: float = 0.0,
    weight_decay_mode: str = "decoupled",
    clip_norm: Optional[float] = None,
    clip_mode: str = "global",
    skip_step: bool = False,
) -> Dict[str, Any]:
    """Actual post-compensation direction; never writes optimizer/parameter state."""
    device = _to64(layers[0].gD).device
    if skip_step:
        return {
            "u_act": None,
            "d_act": None,
            "m_hat_act": None,
            "v_hat_act": None,
            "clip_scale": None,
            "skipped": True,
        }
    eps_values = (
        [float(e) for e in eps_per_layer]
        if eps_per_layer is not None
        else [float(eps)] * len(layers)
    )
    if len(eps_values) != len(layers):
        raise ValueError("eps_per_layer must have one entry per layer")
    g_new = [_to64(layer.gD) + _to64(layer.gI) + _to64(d) for layer, d in zip(layers, delta_g)]
    scales = _clip_scales(g_new, clip_norm, clip_mode, device)
    g_clip = [g * scale for g, scale in zip(g_new, scales)]
    moment_inputs = []
    for layer, g in zip(layers, g_clip):
        theta = _to64(layer.theta) if layer.theta is not None else torch.zeros_like(g)
        if weight_decay_mode == "coupled" and weight_decay != 0.0:
            moment_inputs.append(g + weight_decay * theta)
        else:
            moment_inputs.append(g)
    moments = _moments_and_direction(
        layers,
        moment_inputs,
        betas=betas,
        eps_values=eps_values,
        weight_decay=weight_decay,
        weight_decay_mode=weight_decay_mode,
        device=device,
    )
    return {
        "u_act": moments["u"],
        "d_act": moments["d"],
        "m_hat_act": moments["m_hat"],
        "v_hat_act": moments["v_hat"],
        "clip_scale": scales,
        "skipped": False,
    }


def build_in4_features(
    layers: Sequence[LayerInput],
    baseline: BaselineDirections,
    thresholds: FeatureThresholds = FeatureThresholds(),
) -> FeatureBlock:
    device = _to64(layers[0].gD).device
    per_layer_blocks: List[torch.Tensor] = []
    global_vals: List[torch.Tensor] = []
    m_all = _concat(layers, "m")
    v_all = _concat(layers, "v")
    if m_all is None or v_all is None:
        raise ValueError("IN4 features require per-layer m and v")
    gD_all = _concat(layers, "gD")
    gI_all = _concat(layers, "gI")
    g0_all = gD_all + gI_all
    u_all = torch.cat(baseline.u_base)
    d_all = torch.cat(baseline.d_base)
    m_hat_all = torch.cat(baseline.m_hat)
    v_hat_all = torch.cat(baseline.v_hat)

    n_all = _stable_norm(m_hat_all)
    sv_all = _stable_norm(torch.sqrt(torch.clamp(v_hat_all, min=0.0)))
    u_all_n = _stable_norm(u_all)
    d_all_n = _stable_norm(d_all)
    g0c_all = torch.cat(baseline.g_clip)
    n0c = _stable_norm(g0c_all)
    mask_u = bool(torch.isfinite(u_all_n) and u_all_n > thresholds.eps_u_abs)
    mask_d = bool(torch.isfinite(d_all_n) and d_all_n > thresholds.eps_d_abs)
    mask_g0 = bool(torch.isfinite(n0c) and n0c > thresholds.eps_g_abs)
    mask_trust = mask_u and mask_g0
    eps_uniform = len(set(round(float(e), 15) for e in baseline.eps_adam)) == 1
    eps_ref = float(baseline.eps_adam[0]) if baseline.eps_adam else 0.0
    mask_m_over_v = bool(
        eps_uniform
        and bool(torch.isfinite(n_all))
        and bool(torch.isfinite(v_hat_all).all())
        and bool(torch.isfinite(m_hat_all).all())
        and bool((v_hat_all >= 0).all())
        and bool(sv_all > 0)
    )
    m_over_v = (
        n_all / (sv_all + eps_ref)
        if mask_m_over_v
        else torch.zeros((), dtype=torch.float64)
    )

    # per-element sat/v_infl and normalized state
    for index, (layer, base_u, base_d, g_clip, v_hat, m_hat) in enumerate(
        zip(layers, baseline.u_base, baseline.d_base, baseline.g_clip, baseline.v_hat, baseline.m_hat)
    ):
        n = _to64(layer.gD).numel()
        m = _to64(layer.m)
        v = _to64(layer.v)
        eps_adam = float(baseline.eps_adam[index])
        rms_m = _rms(m)
        rms_sv = _rms(torch.sqrt(torch.clamp(v, min=0.0)))
        rms_u = _rms(base_u)
        mask_m = bool(torch.isfinite(rms_m) and rms_m > thresholds.eps_m_abs)
        mask_v = bool(torch.isfinite(rms_sv) and rms_sv > thresholds.eps_v_abs)
        mask_ul = bool(torch.isfinite(rms_u) and rms_u > thresholds.eps_u_abs)
        m_norm = m / (rms_m + thresholds.eps_m_abs) if mask_m else torch.zeros_like(m)
        sv_norm = torch.sqrt(torch.clamp(v, min=0.0)) / (rms_sv + thresholds.eps_v_abs) if mask_v else torch.zeros_like(v)
        u_norm = base_u / (rms_u + thresholds.eps_u_abs) if mask_ul else torch.zeros_like(base_u)
        mask_sat = torch.isfinite(g_clip) & (torch.abs(g_clip) > thresholds.eps_sat_abs) & (v_hat >= 0)
        mask_v_infl = torch.isfinite(g_clip) & (torch.abs(g_clip) > thresholds.eps_v_infl_abs) & (v_hat >= 0)
        sat = torch.zeros_like(g_clip)
        sat[mask_sat] = torch.sqrt(v_hat[mask_sat]) / (torch.abs(g_clip[mask_sat]) + eps_adam)
        v_infl = torch.zeros_like(g_clip)
        v_infl[mask_v_infl] = v_hat[mask_v_infl] / (
            g_clip[mask_v_infl] * g_clip[mask_v_infl] + eps_adam ** 2
        )
        per_layer_blocks.append(
            torch.stack(
                [
                    m_norm,
                    sv_norm,
                    u_norm,
                    sat,
                    v_infl,
                    _broadcast(float(mask_m), n, device),
                    _broadcast(float(mask_v), n, device),
                    _broadcast(float(mask_ul), n, device),
                    mask_sat.to(torch.float64),
                    mask_v_infl.to(torch.float64),
                ],
                dim=1,
            )
        )

    def _cos(a: torch.Tensor, b: torch.Tensor, mask: bool) -> torch.Tensor:
        if not mask:
            return torch.zeros((), dtype=torch.float64)
        na = _stable_norm(a)
        nb = _stable_norm(b)
        if not (
            bool(torch.isfinite(na))
            and bool(torch.isfinite(nb))
            and bool(na > thresholds.eps_g_abs)
            and bool(nb > thresholds.eps_g_abs)
        ):
            return torch.zeros((), dtype=torch.float64)
        return torch.clamp(torch.dot(a, b) / (na * nb), -1.0, 1.0)

    def _masked_stats(values: torch.Tensor, mask: torch.Tensor) -> List[torch.Tensor]:
        vals = values[mask]
        if vals.numel() == 0:
            z = torch.zeros((), dtype=torch.float64)
            return [z, z, z, z]
        vals = vals[torch.isfinite(vals)]
        if vals.numel() == 0:
            z = torch.zeros((), dtype=torch.float64)
            return [z, z, z, z]
        return [
            vals.mean(),
            torch.median(vals),
            torch.quantile(vals, torch.tensor(0.9, dtype=torch.float64)),
            vals.max(),
        ]

    sat_values = torch.cat(
        [block[:, IN4_PER_ELEMENT_NAMES.index("sat")] for block in per_layer_blocks]
    )
    v_infl_values = torch.cat(
        [block[:, IN4_PER_ELEMENT_NAMES.index("v_infl")] for block in per_layer_blocks]
    )
    sat_mask = torch.cat([block[:, IN4_PER_ELEMENT_NAMES.index("mask_sat")] > 0 for block in per_layer_blocks])
    v_infl_mask = torch.cat([block[:, IN4_PER_ELEMENT_NAMES.index("mask_v_infl")] > 0 for block in per_layer_blocks])
    sat_stats = _masked_stats(sat_values, sat_mask)
    v_infl_stats = _masked_stats(v_infl_values, v_infl_mask)

    wd_ratio = torch.zeros((), dtype=torch.float64)
    if mask_u:
        wd_norm = _stable_norm(torch.cat(baseline.wd_direction))
        wd_ratio = wd_norm / (u_all_n + thresholds.eps_u_abs)
    global_vals = [
        n_all,
        sv_all,
        u_all_n,
        d_all_n,
        _cos(gD_all, u_all, bool(mask_u)),
        _cos(gI_all, u_all, bool(mask_u)),
        _cos(g0_all, u_all, bool(mask_u and mask_g0)),
        _cos(gD_all, d_all, bool(mask_d)),
        _cos(gI_all, d_all, bool(mask_d)),
        u_all_n / (n0c + thresholds.eps_g_abs) if mask_trust else torch.zeros((), dtype=torch.float64),
        wd_ratio,
        torch.tensor(float(sum(baseline.clip_scale) / max(len(baseline.clip_scale), 1)), dtype=torch.float64),
        torch.tensor(float(any(s < 1.0 for s in baseline.clip_scale)), dtype=torch.float64),
        m_over_v,
        *sat_stats,
        *v_infl_stats,
        torch.tensor(float(mask_u), dtype=torch.float64),
        torch.tensor(float(mask_d), dtype=torch.float64),
        torch.tensor(float(mask_trust), dtype=torch.float64),
        torch.tensor(float(mask_m_over_v), dtype=torch.float64),
    ]

    per_layer_features: List[torch.Tensor] = []
    for index, (layer, base_u, base_d, g_clip) in enumerate(
        zip(layers, baseline.u_base, baseline.d_base, baseline.g_clip)
    ):
        n = _to64(layer.gD).numel()
        gD = _to64(layer.gD)
        gI = _to64(layer.gI)
        cos_l = _cos(gD, base_u, bool(_stable_norm(base_u) > thresholds.eps_u_abs))
        cos_il = _cos(gI, base_u, bool(_stable_norm(base_u) > thresholds.eps_u_abs))
        trust_l = _safe_ratio(
            _stable_norm(base_u),
            _stable_norm(g_clip),
            torch.tensor(bool(_stable_norm(base_u) > thresholds.eps_u_abs and _stable_norm(g_clip) > thresholds.eps_g_abs)),
        )
        per_layer_features.append(
            torch.stack(
                [
                    _broadcast(trust_l, n, device),
                    _broadcast(cos_l, n, device),
                    _broadcast(cos_il, n, device),
                    _broadcast(baseline.clip_scale[index], n, device),
                    _broadcast(float(_stable_norm(base_u) > thresholds.eps_u_abs), n, device),
                ],
                dim=1,
            )
        )

    blocks = []
    for block, layer_block in zip(per_layer_blocks, per_layer_features):
        n = block.shape[0]
        glob = torch.stack([_broadcast(v, n, device) for v in global_vals], dim=1)
        blocks.append(torch.cat([block, glob, layer_block], dim=1))
    per_element = torch.cat(blocks, dim=0) if blocks else torch.zeros(
        (_num_params(layers), len(IN4_NAMES)), dtype=torch.float64
    )
    return FeatureBlock(per_element=per_element, names=list(IN4_NAMES))


# ---------------------------------------------------------------------------
# IN5: short history and compensation feedback
# ---------------------------------------------------------------------------
@dataclass
class HistoryState:
    ema_norm_D: float = 0.0
    ema_norm_I: float = 0.0
    ema_cos: float = 0.0
    ema_conf: float = 0.0
    window_norm_D: List[float] = field(default_factory=list)
    window_norm_I: List[float] = field(default_factory=list)
    window_cos: List[float] = field(default_factory=list)
    prev_gD: Optional[torch.Tensor] = None
    prev_gI: Optional[torch.Tensor] = None
    prev_delta_g: Optional[torch.Tensor] = None
    prev_delta_theta: Optional[torch.Tensor] = None
    prev_step_skipped: bool = False
    ema_observations: int = 0


def update_history_state(
    state: HistoryState,
    gD: torch.Tensor,
    gI: torch.Tensor,
    *,
    alpha_ema: float = 0.99,
    window_size: int = 50,
    thresholds: FeatureThresholds = FeatureThresholds(),
    predicted_delta_g: Optional[torch.Tensor] = None,
    actual_delta_theta: Optional[torch.Tensor] = None,
    step_skipped: bool = False,
) -> HistoryState:
    """Return a new history state for the *next* step.

    ``gD``/``gI`` become the previous-step gradients.  ``predicted_delta_g``
    records the prediction produced in this step regardless of whether the
    optimizer applied it.  ``actual_delta_theta`` records a real parameter
    displacement only; when ``step_skipped`` is true it is forced to None.
    EMA/window/observation updates happen only for valid gradient observations.
    The input state is never mutated.
    """
    gD = _to64(gD)
    gI = _to64(gI)
    valid_observation = _ema_observation_is_valid(gD, gI, thresholds)
    nD = float(_stable_norm(gD).item())
    nI = float(_stable_norm(gI).item())
    if valid_observation:
        cos = torch.zeros((), dtype=torch.float64)
        if nD > 0 and nI > 0:
            cos = torch.clamp(torch.dot(gD, gI) / (nD * nI), -1.0, 1.0)
        conf = max(0.0, -float(cos.item()))
        ema_norm_D = alpha_ema * state.ema_norm_D + (1.0 - alpha_ema) * nD
        ema_norm_I = alpha_ema * state.ema_norm_I + (1.0 - alpha_ema) * nI
        ema_cos = alpha_ema * state.ema_cos + (1.0 - alpha_ema) * float(cos.item())
        ema_conf = alpha_ema * state.ema_conf + (1.0 - alpha_ema) * conf
        window_norm_D = (state.window_norm_D + [nD])[-window_size:]
        window_norm_I = (state.window_norm_I + [nI])[-window_size:]
        window_cos = (state.window_cos + [float(cos.item())])[-window_size:]
        ema_observations = state.ema_observations + 1
    else:
        ema_norm_D = state.ema_norm_D
        ema_norm_I = state.ema_norm_I
        ema_cos = state.ema_cos
        ema_conf = state.ema_conf
        window_norm_D = list(state.window_norm_D)
        window_norm_I = list(state.window_norm_I)
        window_cos = list(state.window_cos)
        ema_observations = state.ema_observations
    next_delta_g = _to64(predicted_delta_g).clone() if predicted_delta_g is not None else None
    next_delta_theta = (
        None
        if step_skipped
        else (_to64(actual_delta_theta).clone() if actual_delta_theta is not None else None)
    )
    return HistoryState(
        ema_norm_D=ema_norm_D,
        ema_norm_I=ema_norm_I,
        ema_cos=ema_cos,
        ema_conf=ema_conf,
        window_norm_D=window_norm_D,
        window_norm_I=window_norm_I,
        window_cos=window_cos,
        prev_gD=gD.clone(),
        prev_gI=gI.clone(),
        prev_delta_g=next_delta_g,
        prev_delta_theta=next_delta_theta,
        prev_step_skipped=bool(step_skipped),
        ema_observations=ema_observations,
    )


IN5_NAMES = [
    "ema_norm_D",
    "ema_norm_I",
    "ema_cos",
    "ema_conf",
    "window_norm_D_mean",
    "window_norm_D_std",
    "window_norm_I_mean",
    "window_norm_I_std",
    "window_cos_mean",
    "window_cos_std",
    "temporal_cos_D",
    "temporal_cos_I",
    "comp_norm_ratio",
    "comp_cos_gD",
    "comp_cos_gI",
    "displacement_norm_ratio",
    "displacement_cos_gD",
    "displacement_cos_gI",
    "delta_L_D",
    "delta_L_I",
    "previous_skip_flag",
    "mask_component",
]


def _cos_masked(a: torch.Tensor, b: torch.Tensor, mask: bool, eps: float = 1e-12) -> torch.Tensor:
    if not mask:
        return torch.zeros((), dtype=torch.float64)
    na = _stable_norm(a)
    nb = _stable_norm(b)
    if not (
        bool(torch.isfinite(na))
        and bool(torch.isfinite(nb))
        and bool(na > eps)
        and bool(nb > eps)
    ):
        return torch.zeros((), dtype=torch.float64)
    return torch.clamp(torch.dot(a, b) / (na * nb), -1.0, 1.0)


def build_in5_features(
    layers: Sequence[LayerInput],
    *,
    history_state: Optional[HistoryState] = None,
    current_losses: Optional[Mapping[str, float]] = None,
    previous_losses: Optional[Mapping[str, float]] = None,
    prev_flags: Optional[Mapping[str, Any]] = None,
    thresholds: FeatureThresholds = FeatureThresholds(),
) -> FeatureBlock:
    state = history_state or HistoryState()
    gD = _concat(layers, "gD")
    gI = _concat(layers, "gI")
    theta = _concat(layers, "theta")
    n = _num_params(layers)
    device = _to64(layers[0].gD).device
    values: List[torch.Tensor] = []

    def _stat(vals: List[float], mode: str) -> torch.Tensor:
        if not vals:
            return torch.zeros((), dtype=torch.float64)
        t = torch.tensor(vals, dtype=torch.float64)
        if mode == "mean":
            return t.mean()
        if mode == "std":
            return t.std(unbiased=False)
        z = torch.zeros((), dtype=torch.float64)
        return z

    values.extend(
        [
            torch.tensor(state.ema_norm_D, dtype=torch.float64),
            torch.tensor(state.ema_norm_I, dtype=torch.float64),
            torch.tensor(state.ema_cos, dtype=torch.float64),
            torch.tensor(state.ema_conf, dtype=torch.float64),
            _stat(state.window_norm_D, "mean"),
            _stat(state.window_norm_D, "std"),
            _stat(state.window_norm_I, "mean"),
            _stat(state.window_norm_I, "std"),
            _stat(state.window_cos, "mean"),
            _stat(state.window_cos, "std"),
        ]
    )
    prevD = state.prev_gD
    prevI = state.prev_gI
    values.extend(
        [
            _cos_masked(gD, prevD, bool(prevD is not None), thresholds.eps_g_abs),
            _cos_masked(gI, prevI, bool(prevI is not None), thresholds.eps_g_abs),
        ]
    )
    delta_g = state.prev_delta_g
    if delta_g is not None and _stable_norm(delta_g) > thresholds.eps_g_abs:
        comp_ratio = _stable_norm(delta_g) / (_stable_norm(gD + gI) + thresholds.eps_g_abs)
        values.extend(
            [
                comp_ratio,
                _cos_masked(gD, delta_g, True, thresholds.eps_g_abs),
                _cos_masked(gI, delta_g, True, thresholds.eps_g_abs),
            ]
        )
        comp_mask = 1.0
    else:
        values.extend([torch.zeros((), dtype=torch.float64)] * 3)
        comp_mask = 0.0

    delta_theta = state.prev_delta_theta
    if delta_theta is not None and _stable_norm(delta_theta) > thresholds.eps_theta_abs:
        norm_theta = _stable_norm(theta) if theta is not None else torch.zeros((), dtype=torch.float64)
        disp_ratio = _stable_norm(delta_theta) / (norm_theta + thresholds.eps_theta_abs)
        values.extend(
            [
                disp_ratio,
                _cos_masked(gD, delta_theta, True, thresholds.eps_g_abs),
                _cos_masked(gI, delta_theta, True, thresholds.eps_g_abs),
            ]
        )
        disp_mask = 1.0
    else:
        values.extend([torch.zeros((), dtype=torch.float64)] * 3)
        disp_mask = 0.0

    cur = current_losses or {}
    prev = previous_losses or {}
    for key in ("L_D", "L_I"):
        values.append(torch.tensor(_float_or_zero(cur, key) - _float_or_zero(prev, key), dtype=torch.float64))
    if history_state is not None:
        previous_skip = bool(history_state.prev_step_skipped)
    else:
        previous_skip = bool((prev_flags or {}).get("step_skipped", False))
    values.append(torch.tensor(float(previous_skip), dtype=torch.float64))
    values.append(torch.tensor(float(bool(comp_mask or disp_mask)), dtype=torch.float64))
    feats = torch.stack([_broadcast(v, n, device) for v in values], dim=1)
    return FeatureBlock(
        per_element=feats,
        names=list(IN5_NAMES),
        masks={"comp_mask": comp_mask, "displacement_mask": disp_mask},
    )


# ---------------------------------------------------------------------------
# IN6: parameter and module structure
# ---------------------------------------------------------------------------
IN6_NAMES = [
    "theta_normed",
    "abs_theta_normed",
    "sign_theta",
    "theta_norm_l",
    "theta_mean_l",
    "theta_std_l",
    "theta_q10_l",
    "theta_q50_l",
    "theta_q90_l",
    "depth_ratio",
    "layer_type_embed",
    "layer_type_block",
    "layer_type_final",
    "layer_type_other",
    "mask_theta_l",
]


def build_in6_features(
    layers: Sequence[LayerInput],
    thresholds: FeatureThresholds = FeatureThresholds(),
) -> FeatureBlock:
    device = _to64(layers[0].gD).device
    blocks: List[torch.Tensor] = []
    theta_all = _concat(layers, "theta")
    if theta_all is None:
        raise ValueError("IN6 features require per-layer theta")
    for layer in layers:
        theta = _to64(layer.theta)
        n = theta.numel()
        rms = _rms(theta)
        mask = bool(torch.isfinite(rms) and rms > thresholds.eps_theta_abs)
        theta_norm = theta / (rms + thresholds.eps_theta_abs) if mask else torch.zeros_like(theta)
        theta_norm = torch.clamp(theta_norm, min=-5.0, max=5.0)
        if theta.numel():
            mean = theta.mean()
            std = theta.std(unbiased=False)
            q10, q50, q90 = _quantiles(theta)
            norm_l = _stable_norm(theta)
        else:
            z = torch.zeros((), dtype=torch.float64)
            mean = std = q10 = q50 = q90 = norm_l = z
        kind = layer.layer_type
        type_vec = [
            1.0 if kind in ("patch_embed", "condition_embed") else 0.0,
            1.0 if kind == "block" else 0.0,
            1.0 if kind == "final_layer" else 0.0,
            1.0 if kind not in ("patch_embed", "condition_embed", "block", "final_layer") else 0.0,
        ]
        layer_vals = [
            _broadcast(norm_l, n, device),
            _broadcast(mean, n, device),
            _broadcast(std, n, device),
            _broadcast(q10, n, device),
            _broadcast(q50, n, device),
            _broadcast(q90, n, device),
            _broadcast(layer.depth_ratio, n, device),
        ] + [_broadcast(v, n, device) for v in type_vec]
        blocks.append(
            torch.stack(
                [
                    theta_norm,
                    torch.abs(theta_norm),
                    torch.sign(theta),
                ]
                + layer_vals
                + [_broadcast(float(mask), n, device)],
                dim=1,
            )
        )
    feats = torch.cat(blocks, dim=0) if blocks else torch.zeros((_num_params(layers), len(IN6_NAMES)), dtype=torch.float64)
    return FeatureBlock(per_element=feats, names=list(IN6_NAMES))


# ---------------------------------------------------------------------------
# convenience bundle
# ---------------------------------------------------------------------------
def build_input_feature_bundle(
    layers: Sequence[LayerInput],
    *,
    s_ref_D: float,
    s_ref_I: float,
    progress: float,
    lr_ratio: float,
    betas: Sequence[float] = (0.9, 0.95),
    eps: float = 1e-8,
    eps_per_layer: Optional[Sequence[float]] = None,
    weight_decay: float = 0.0,
    weight_decay_mode: str = "decoupled",
    clip_norm: Optional[float] = None,
    clip_mode: str = "global",
    loss_stats: Optional[Mapping[str, Any]] = None,
    batch_stats: Optional[Mapping[str, Any]] = None,
    alphaflow_stats: Optional[Mapping[str, Any]] = None,
    per_sample_loss: Optional[torch.Tensor] = None,
    history_state: Optional[HistoryState] = None,
    current_losses: Optional[Mapping[str, float]] = None,
    previous_losses: Optional[Mapping[str, float]] = None,
    prev_flags: Optional[Mapping[str, Any]] = None,
    thresholds: FeatureThresholds = FeatureThresholds(),
) -> FeatureBundle:
    blocks: Dict[str, FeatureBlock] = {
        "B": build_base_features(
            layers,
            s_ref_D=s_ref_D,
            s_ref_I=s_ref_I,
            progress=progress,
            lr_ratio=lr_ratio,
            thresholds=thresholds,
        ),
        "IN1": build_in1_features(layers, thresholds),
        "IN2": build_in2_features(layers, thresholds, history_state=history_state),
        "IN3": build_in3_features(
            layers,
            loss_stats=loss_stats,
            batch_stats=batch_stats,
            alphaflow_stats=alphaflow_stats,
            per_sample_loss=per_sample_loss,
            thresholds=thresholds,
        ),
    }
    baseline = compute_baseline_directions(
        layers,
        betas=betas,
        eps=eps,
        eps_per_layer=eps_per_layer,
        weight_decay=weight_decay,
        weight_decay_mode=weight_decay_mode,
        clip_norm=clip_norm,
        clip_mode=clip_mode,
    )
    blocks["IN4"] = build_in4_features(layers, baseline, thresholds)
    blocks["IN5"] = build_in5_features(
        layers,
        history_state=history_state,
        current_losses=current_losses,
        previous_losses=previous_losses,
        prev_flags=prev_flags,
        thresholds=thresholds,
    )
    blocks["IN6"] = build_in6_features(layers, thresholds)
    return FeatureBundle(
        blocks=blocks,
        info={
            "gradient_definition": "weighted AlphaFlow gradients g_D=grad L_D, g_I=grad L_I",
            "thresholds": thresholds.__dict__,
            "baseline_clip_scale": baseline.clip_scale,
        },
    )
