"""Scheme-3 T1-g-b actual-Adam H-relative objective."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

KAPPA = 0.05
EPS_NUM = 1e-12
EPS_G = 1e-12
EPS_THETA = 1e-12


@dataclass(frozen=True)
class FunctionalAdamState:
    m: torch.Tensor
    v: torch.Tensor
    step: int


def functional_adam_direction(
    grad: torch.Tensor,
    state: FunctionalAdamState,
    *,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
) -> torch.Tensor:
    """Pure functional Adam direction; never mutates optimizer state."""
    if state.m.shape != grad.shape or state.v.shape != grad.shape:
        raise ValueError("Functional Adam state shape mismatch.")
    g = torch.as_tensor(grad, dtype=torch.float64)
    m = torch.as_tensor(state.m, dtype=torch.float64)
    v = torch.as_tensor(state.v, dtype=torch.float64)
    beta1, beta2 = betas
    step = int(state.step)
    m_new = beta1 * m + (1.0 - beta1) * g
    v_new = beta2 * v + (1.0 - beta2) * g * g
    bias1 = 1.0 - beta1 ** step
    bias2 = 1.0 - beta2 ** step
    m_hat = m_new / bias1 if bias1 > 0 else torch.zeros_like(m_new)
    v_hat = v_new / bias2 if bias2 > 0 else torch.zeros_like(v_new)
    update = m_hat / (torch.sqrt(v_hat) + float(eps))
    if weight_decay:
        update = update + float(weight_decay) * torch.as_tensor(grad, dtype=torch.float64)
    return -float(lr) * update


def _flatten(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([torch.as_tensor(t, dtype=torch.float64).reshape(-1) for t in tensors])


def _norm(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.linalg.vector_norm(_flatten(tensors))


@dataclass(frozen=True)
class T1Result:
    loss: torch.Tensor
    valid: bool
    valid_d: bool
    valid_i: bool
    valid_path: bool
    valid_comp: bool
    r_d0: torch.Tensor
    r_d1: torch.Tensor
    r_i0: torch.Tensor
    r_i1: torch.Tensor


def _r(g: torch.Tensor, delta: torch.Tensor, delta0_norm: torch.Tensor) -> torch.Tensor:
    g_norm = torch.linalg.vector_norm(g)
    if float(g_norm) <= EPS_G or float(delta0_norm) <= EPS_THETA:
        return torch.zeros((), dtype=torch.float64)
    return -torch.dot(g, delta) / (g_norm * delta0_norm + EPS_NUM)


def t1_hrel_loss(
    grads_d: Sequence[torch.Tensor],
    grads_i: Sequence[torch.Tensor],
    delta0: Sequence[torch.Tensor],
    delta1: Sequence[torch.Tensor],
    *,
    kappa: float = KAPPA,
    valid_path: bool = True,
    valid_comp: bool = True,
) -> T1Result:
    """Compute the frozen H-relative loss for one real/counterfactual pair."""
    if not (len(grads_d) == len(grads_i) == len(delta0) == len(delta1)):
        raise ValueError("T1 tensor lists must have equal lengths.")
    gd = _flatten(grads_d)
    gi = _flatten(grads_i)
    d0 = _flatten(delta0)
    d1 = _flatten(delta1)
    d0_norm = torch.linalg.vector_norm(d0)
    valid_d = bool(torch.isfinite(gd).all() and torch.isfinite(d0).all() and torch.isfinite(d1).all())
    valid_i = bool(torch.isfinite(gi).all() and torch.isfinite(d0).all() and torch.isfinite(d1).all())
    valid_d = valid_d and bool(torch.linalg.vector_norm(gd) > EPS_G) and bool(d0_norm > EPS_THETA)
    valid_i = valid_i and bool(torch.linalg.vector_norm(gi) > EPS_G) and bool(d0_norm > EPS_THETA)
    r_d0 = _r(gd, d0, d0_norm) if valid_d else torch.zeros((), dtype=torch.float64)
    r_d1 = _r(gd, d1, d0_norm) if valid_d else torch.zeros((), dtype=torch.float64)
    r_i0 = _r(gi, d0, d0_norm) if valid_i else torch.zeros((), dtype=torch.float64)
    r_i1 = _r(gi, d1, d0_norm) if valid_i else torch.zeros((), dtype=torch.float64)
    h_d = torch.clamp(r_d0 - float(kappa) - r_d1, min=0.0).square()
    h_i = torch.clamp(r_i0 - float(kappa) - r_i1, min=0.0).square()
    terms = []
    if valid_d:
        terms.append(h_d)
    if valid_i:
        terms.append(h_i)
    valid = bool(valid_path and valid_comp and len(terms) > 0)
    loss = torch.stack(terms).mean() if valid else torch.zeros((), dtype=torch.float64)
    return T1Result(
        loss=loss,
        valid=valid,
        valid_d=valid_d,
        valid_i=valid_i,
        valid_path=bool(valid_path),
        valid_comp=bool(valid_comp),
        r_d0=r_d0,
        r_d1=r_d1,
        r_i0=r_i0,
        r_i1=r_i1,
    )
