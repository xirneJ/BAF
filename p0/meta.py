"""P0 T2 meta-gradient reference checks (CPU, float64).

Frozen T2 semantics (v3.14):
- ``1 <= K_unroll <= K_update``;
- phi is constant inside a window and is updated only at the window end;
- the first ``K_update - K_unroll`` real steps are ordinary (no graph);
- the last ``K_unroll`` steps are differentiable; at the start of the
  differentiable segment the state is a detached copy of the true state;
- per-step ``g_D, g_I`` are detached => stop-gradient / first-order meta path,
  NOT full higher-order meta-gradient.

This module builds a tiny scalar quadratic model so the semantics can be
verified with finite differences and with an independent truncated reference.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch

from .adamw import manual_adamw_step


def _quadratic_grad(theta: torch.Tensor, a: float) -> torch.Tensor:
    # loss = 0.5*(theta-a)^2  =>  d loss / d theta = theta-a
    return theta - a


def _step(theta, m, v, g_new, step: int, *, lr: float, betas, eps):
    params, state = manual_adamw_step(
        [theta],
        [g_new],
        [(m, v)],
        step,
        lrs=[lr],
        weight_decays=[0.0],
        betas=betas,
        eps=eps,
    )
    return params[0], state[0][0], state[0][1]


def run_meta_window(
    theta0: torch.Tensor,
    m0: torch.Tensor,
    v0: torch.Tensor,
    phi: torch.Tensor,
    targets: Sequence[float],
    target_b: float,
    *,
    lr: float = 0.1,
    k_update: int = 4,
    k_unroll: int = 2,
    betas=(0.9, 0.999),
    eps: float = 1e-8,
):
    """Run one T2 window.

    Returns a dict with final ``theta, m, v``, ``loss`` (graph attached to phi),
    and detached snapshots of every step (for trajectory/truncation checks).
    """
    if not (1 <= k_unroll <= k_update):
        raise ValueError("frozen constraint requires 1 <= K_unroll <= K_update")
    if len(targets) != k_update:
        raise ValueError("targets must have K_update entries")

    theta = theta0.clone().detach()
    m = m0.clone().detach()
    v = v0.clone().detach()
    snapshots: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    no_grad_steps = k_update - k_unroll
    for t in range(k_update):
        g0 = _quadratic_grad(theta, targets[t]).detach()
        g_new = g0 + phi
        if t < no_grad_steps:
            with torch.no_grad():
                theta, m, v = _step(
                    theta, m, v, g_new, t + 1, lr=lr, betas=betas, eps=eps
                )
        else:
            theta, m, v = _step(
                theta, m, v, g_new, t + 1, lr=lr, betas=betas, eps=eps
            )
        snapshots.append(
            (theta.detach().clone(), m.detach().clone(), v.detach().clone())
        )

    loss = 0.5 * (theta - target_b) ** 2
    return {
        "theta": theta,
        "m": m,
        "v": v,
        "loss": loss,
        "snapshots": snapshots,
        "no_grad_steps": no_grad_steps,
        "k_update": k_update,
        "k_unroll": k_unroll,
    }


def truncated_reference_grad(
    theta0: torch.Tensor,
    m0: torch.Tensor,
    v0: torch.Tensor,
    phi: torch.Tensor,
    targets: Sequence[float],
    target_b: float,
    *,
    lr: float = 0.1,
    k_update: int = 4,
    k_unroll: int = 2,
    betas=(0.9, 0.999),
    eps: float = 1e-8,
):
    """Independent recomputation of the *truncated* meta-gradient.

    Runs the ordinary prefix under ``no_grad`` to get the detached state at the
    start of the differentiable segment, then recomputes the last ``K_unroll``
    steps with a graph and returns d(loss)/d(phi).
    """
    if not (1 <= k_unroll <= k_update):
        raise ValueError("frozen constraint requires 1 <= K_unroll <= K_update")

    phi = phi.detach().clone().requires_grad_(True)

    theta = theta0.clone().detach()
    m = m0.clone().detach()
    v = v0.clone().detach()
    prefix = k_update - k_unroll
    with torch.no_grad():
        for t in range(prefix):
            g_new = (_quadratic_grad(theta, targets[t]) + phi).detach()
            theta, m, v = _step(
                theta, m, v, g_new, t + 1, lr=lr, betas=betas, eps=eps
            )

    theta = theta.detach()
    m = m.detach()
    v = v.detach()
    for t in range(prefix, k_update):
        g_new = _quadratic_grad(theta, targets[t]).detach() + phi
        theta, m, v = _step(
            theta, m, v, g_new, t + 1, lr=lr, betas=betas, eps=eps
        )
    loss = 0.5 * (theta - target_b) ** 2
    grad, = torch.autograd.grad(loss, phi)
    return grad, loss.detach()
