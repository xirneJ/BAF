"""P0 differentiable AdamW reference implementation (CPU, float64).

Frozen semantics to match PyTorch ``torch.optim.AdamW``:
- bias correction with the global step,
- eps *outside* the square root,
- decoupled weight decay ``p <- p*(1 - lr*wd) - lr*mhat/(sqrt(vhat)+eps)``,
- global-norm gradient clipping applied to the *full* gradient set before the
  first/second moment update (torch ``clip_grad_norm_`` uses ``max_norm /
  (total_norm + 1e-6)``).

The same function is used for the real training path (detach afterwards) and
for the virtual differentiable path; equality is tested in
``p0/tests/test_adamw.py``.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import torch

CLIP_EPS = 1e-6  # matches torch.nn.utils.clip_grad_norm_


def manual_adamw_step(
    params: Sequence[torch.Tensor],
    grads: Sequence[torch.Tensor],
    state: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    step: int,
    *,
    lrs: Sequence[float],
    weight_decays: Sequence[float],
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    clip_max_norm: float | None = None,
):
    """One manual AdamW step.

    Returns ``(new_params, new_state)``. Gradients are detached internally;
    the graph for phi flows through ``grads`` only if the caller passes
    differentiable tensors (used by the T2 meta path).
    """
    beta1, beta2 = betas
    glist = list(grads)
    plist = list(params)
    if clip_max_norm is not None:
        total_sq = torch.zeros((), dtype=torch.float64)
        for g in glist:
            total_sq = total_sq + torch.sum(g * g)
        total_norm = torch.sqrt(total_sq)
        clip_coef = clip_max_norm / (total_norm + CLIP_EPS)
        clip_coef = torch.clamp(clip_coef, max=1.0)
        glist = [g * clip_coef for g in glist]

    bias_correction1 = 1.0 - beta1 ** step
    bias_correction2 = 1.0 - beta2 ** step

    new_params: List[torch.Tensor] = []
    new_state: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for p, g, (m, v), lr, wd in zip(plist, glist, state, lrs, weight_decays):
        m2 = beta1 * m + (1.0 - beta1) * g
        v2 = beta2 * v + (1.0 - beta2) * g * g
        mhat = m2 / bias_correction1
        vhat = v2 / bias_correction2
        p2 = p * (1.0 - lr * wd) - lr * mhat / (torch.sqrt(vhat) + eps)
        new_params.append(p2)
        new_state.append((m2, v2))
    return new_params, new_state


def init_state(params: Iterable[torch.Tensor]):
    return [
        (
            torch.zeros_like(p, dtype=torch.float64),
            torch.zeros_like(p, dtype=torch.float64),
        )
        for p in params
    ]
