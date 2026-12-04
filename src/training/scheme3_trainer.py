"""Scheme-3 gradient combination primitives.

This module implements the frozen main-gradient equation:
    g_main = g_D + g_I + Delta g_phi
    g_total = g_aux + g_main

It is intentionally independent of the AlphaFlow training loop.  The loop
integration must supply weighted batch gradients, features, and the real
optimizer state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from src.experiment.scheme3.compensation import CompensationOutput, fixed_norm_compensation

RHO = 0.1


@dataclass(frozen=True)
class Scheme3GradientResult:
    total: list[torch.Tensor]
    main: list[torch.Tensor]
    delta: list[torch.Tensor]
    compensation: CompensationOutput
    finite: bool


def _same_structure(*groups: Sequence[torch.Tensor]) -> None:
    if not groups:
        raise ValueError("At least one gradient group is required.")
    reference = [torch.as_tensor(g).shape for g in groups[0]]
    for group in groups[1:]:
        if [torch.as_tensor(g).shape for g in group] != reference:
            raise ValueError("Scheme-3 gradient groups have different shapes.")


def combine_scheme3_gradients(
    grads_d: Sequence[torch.Tensor],
    grads_i: Sequence[torch.Tensor],
    grads_aux: Sequence[torch.Tensor],
    features: Sequence[torch.Tensor],
    compensation: Callable[[Sequence[torch.Tensor]], Sequence[torch.Tensor]],
    *,
    rho: float = RHO,
) -> Scheme3GradientResult:
    """Combine data/integral/aux gradients with fixed-norm compensation."""
    _same_structure(grads_d, grads_i, grads_aux)
    g0 = [torch.as_tensor(a) + torch.as_tensor(b) for a, b in zip(grads_d, grads_i)]
    raw_delta = compensation(features)
    if len(raw_delta) != len(g0):
        raise ValueError("Compensation output count does not match g0.")
    comp = fixed_norm_compensation(raw_delta, g0, rho=rho)
    main = [
        torch.as_tensor(g0_i) + torch.as_tensor(d)
        for g0_i, d in zip(g0, comp.delta)
    ]
    total = [
        torch.as_tensor(aux) + torch.as_tensor(main_i)
        for aux, main_i in zip(grads_aux, main)
    ]
    finite = all(bool(torch.isfinite(t).all()) for t in total)
    return Scheme3GradientResult(
        total=total,
        main=main,
        delta=list(comp.delta),
        compensation=comp,
        finite=finite,
    )


def assign_grads(parameters: Sequence[torch.nn.Parameter], grads: Sequence[torch.Tensor]) -> None:
    if len(parameters) != len(grads):
        raise ValueError("Parameter/gradient count mismatch.")
    for parameter, grad in zip(parameters, grads):
        parameter.grad = torch.as_tensor(grad, dtype=parameter.dtype, device=parameter.device)


def optimizer_step_from_total(
    optimizer: torch.optim.Optimizer,
    parameters: Sequence[torch.nn.Parameter],
    total_grads: Sequence[torch.Tensor],
) -> None:
    """Assign combined grads and perform one real optimizer step.

    The caller owns successful-update classification and budget accounting.
    """
    optimizer.zero_grad(set_to_none=True)
    assign_grads(parameters, total_grads)
    optimizer.step()
