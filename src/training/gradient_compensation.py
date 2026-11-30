"""Conflict-aware gradient combination for two shared-parameter objectives.

The module deliberately performs only first-order autograd.  It computes the
two gradients at the current parameter state, combines them into one update
direction, and leaves the optimizer itself unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

CompensationMode = Literal["direction", "interval", "joint", "bgc"]


@dataclass
class GradientStatistics:
    dot: torch.Tensor
    norm_direction: torch.Tensor
    norm_interval: torch.Tensor
    cosine: torch.Tensor
    lambda_direction: torch.Tensor
    lambda_interval: torch.Tensor
    total_dot_direction: torch.Tensor
    total_dot_interval: torch.Tensor
    conflict: bool
    opposed: bool


def _zero_scalar(reference: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor:
    if reference is None:
        return torch.zeros((), dtype=dtype)
    return torch.zeros((), dtype=dtype, device=reference.device)


def _iter_gradient_pairs(
    grad_direction: Sequence[torch.Tensor | None],
    grad_interval: Sequence[torch.Tensor | None],
):
    if len(grad_direction) != len(grad_interval):
        raise ValueError(
            "grad_direction and grad_interval must contain the same number of tensors, "
            f"got {len(grad_direction)} and {len(grad_interval)}."
        )
    yield from zip(grad_direction, grad_interval)


def _working_dtype(
    grad_direction: Sequence[torch.Tensor | None],
    grad_interval: Sequence[torch.Tensor | None],
) -> torch.dtype:
    for grad in (*grad_direction, *grad_interval):
        if grad is not None and grad.dtype == torch.float64:
            return torch.float64
    return torch.float32


def compute_gradient_statistics(
    grad_direction: Sequence[torch.Tensor | None],
    grad_interval: Sequence[torch.Tensor | None],
    *,
    eps: float = 1e-12,
    conflict_tol: float = 1e-8,
    collinear_tol: float = 1e-6,
) -> GradientStatistics:
    """Compute scalar BGC quantities without materializing flattened copies."""

    dtype = _working_dtype(grad_direction, grad_interval)
    reference = next(
        (grad for grad in (*grad_direction, *grad_interval) if grad is not None),
        None,
    )
    zero = _zero_scalar(reference, dtype)
    a = zero.clone()
    b = zero.clone()
    c = zero.clone()

    for direction, interval in _iter_gradient_pairs(grad_direction, grad_interval):
        if direction is None and interval is None:
            continue
        direction_f = direction.to(dtype) if direction is not None else torch.zeros_like(interval, dtype=dtype)
        interval_f = interval.to(dtype) if interval is not None else torch.zeros_like(direction, dtype=dtype)
        a = a + direction_f.square().sum()
        b = b + interval_f.square().sum()
        c = c + (direction_f * interval_f).sum()

    norm_direction = a.sqrt()
    norm_interval = b.sqrt()
    gradient_product = norm_direction * norm_interval
    cosine = c / (gradient_product + eps)
    conflict = bool(c < -conflict_tol * gradient_product)

    if gradient_product <= eps:
        conflict = False
        opposed = False
        lambda_direction = zero.clone()
        lambda_interval = zero.clone()
    elif conflict:
        normalized_sq = c.square() / (a * b + eps)
        opposed = bool(normalized_sq >= 1.0 - collinear_tol)
        if opposed:
            lambda_direction = zero.clone()
            lambda_interval = zero.clone()
        else:
            lambda_direction = 0.5 * (-c / b + a / (-c))
            lambda_interval = 0.5 * (-c / a + b / (-c))
    else:
        opposed = False
        lambda_direction = zero.clone()
        lambda_interval = zero.clone()

    return GradientStatistics(
        dot=c,
        norm_direction=norm_direction,
        norm_interval=norm_interval,
        cosine=cosine,
        lambda_direction=lambda_direction,
        lambda_interval=lambda_interval,
        total_dot_direction=zero.clone(),
        total_dot_interval=zero.clone(),
        conflict=conflict,
        opposed=opposed,
    )


def _combine_pair(
    direction: torch.Tensor | None,
    interval: torch.Tensor | None,
    *,
    mode: CompensationMode,
    lambda_direction: torch.Tensor,
    lambda_interval: torch.Tensor,
    opposed: bool,
) -> torch.Tensor | None:
    if direction is None and interval is None:
        return None
    if direction is None:
        direction = torch.zeros_like(interval)
    if interval is None:
        interval = torch.zeros_like(direction)

    if mode == "direction":
        return direction
    if mode == "interval":
        return interval
    if mode == "joint":
        return 0.5 * (direction + interval)
    if mode == "bgc":
        if opposed:
            return torch.zeros_like(direction)
        direction_update = direction + lambda_direction.to(direction.dtype) * interval
        interval_update = interval + lambda_interval.to(interval.dtype) * direction
        return 0.5 * (direction_update + interval_update)
    raise ValueError(f"Unknown compensation mode: {mode!r}")


def combine_gradients(
    grad_direction: Sequence[torch.Tensor | None],
    grad_interval: Sequence[torch.Tensor | None],
    *,
    mode: CompensationMode = "bgc",
    eps: float = 1e-12,
    conflict_tol: float = 1e-8,
    collinear_tol: float = 1e-6,
) -> tuple[list[torch.Tensor | None], GradientStatistics]:
    """Construct one update direction from two shared-parameter gradients."""

    stats = compute_gradient_statistics(
        grad_direction,
        grad_interval,
        eps=eps,
        conflict_tol=conflict_tol,
        collinear_tol=collinear_tol,
    )
    combined = [
        _combine_pair(
            direction,
            interval,
            mode=mode,
            lambda_direction=stats.lambda_direction,
            lambda_interval=stats.lambda_interval,
            opposed=stats.opposed,
        )
        for direction, interval in _iter_gradient_pairs(grad_direction, grad_interval)
    ]

    total_dot_direction = stats.dot.new_zeros(())
    total_dot_interval = stats.dot.new_zeros(())
    for direction, interval, total in zip(grad_direction, grad_interval, combined):
        if total is None:
            continue
        total_f = total.to(stats.dot.dtype)
        if direction is not None:
            total_dot_direction = total_dot_direction + (direction.to(stats.dot.dtype) * total_f).sum()
        if interval is not None:
            total_dot_interval = total_dot_interval + (interval.to(stats.dot.dtype) * total_f).sum()

    stats.total_dot_direction = total_dot_direction
    stats.total_dot_interval = total_dot_interval
    return combined, stats


def _unscale_statistics(stats: GradientStatistics, scale_squared: float) -> GradientStatistics:
    if scale_squared <= 0.0:
        raise ValueError(f"scale_squared must be positive, got {scale_squared}.")
    stats.dot = stats.dot / scale_squared
    stats.norm_direction = stats.norm_direction / scale_squared**0.5
    stats.norm_interval = stats.norm_interval / scale_squared**0.5
    stats.total_dot_direction = stats.total_dot_direction / scale_squared
    stats.total_dot_interval = stats.total_dot_interval / scale_squared
    return stats


class GradientCompensationAccumulator:
    """Accumulate raw g_D/g_I over microbatches, then combine them once."""

    def __init__(self, parameters: Sequence[torch.nn.Parameter]):
        self.parameters = [parameter for parameter in parameters if parameter.requires_grad]
        if not self.parameters:
            raise ValueError("GradientCompensationAccumulator requires trainable parameters.")
        self.grad_direction: list[torch.Tensor | None] = [None] * len(self.parameters)
        self.grad_interval: list[torch.Tensor | None] = [None] * len(self.parameters)
        self._gradient_scale = 1.0
        self._finalized = False
        self.last_statistics: GradientStatistics | None = None

    @staticmethod
    def _accumulate_gradient(
        accumulated: torch.Tensor | None,
        gradient: torch.Tensor | None,
        *,
        scale: float,
    ) -> torch.Tensor | None:
        if gradient is None:
            return accumulated
        contribution = gradient.detach() * scale
        if accumulated is None:
            return contribution
        accumulated.add_(contribution)
        return accumulated

    def accumulate(
        self,
        loss_direction: torch.Tensor,
        loss_interval: torch.Tensor,
        *,
        scale: float = 1.0,
        grad_scaler: torch.amp.GradScaler | None = None,
    ) -> None:
        if self._finalized:
            raise RuntimeError("Cannot accumulate after finalize(); create a new accumulator per optimizer step.")
        if not loss_direction.requires_grad or not loss_interval.requires_grad:
            raise ValueError("Both objectives must require gradients.")

        self._gradient_scale = float(grad_scaler.get_scale()) if grad_scaler is not None else 1.0
        direction_objective = grad_scaler.scale(loss_direction * scale) if grad_scaler is not None else loss_direction * scale
        interval_objective = grad_scaler.scale(loss_interval * scale) if grad_scaler is not None else loss_interval * scale

        direction_grads = torch.autograd.grad(
            direction_objective,
            self.parameters,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        interval_grads = torch.autograd.grad(
            interval_objective,
            self.parameters,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )

        for idx, (direction_grad, interval_grad) in enumerate(zip(direction_grads, interval_grads)):
            self.grad_direction[idx] = self._accumulate_gradient(
                self.grad_direction[idx], direction_grad, scale=1.0
            )
            self.grad_interval[idx] = self._accumulate_gradient(
                self.grad_interval[idx], interval_grad, scale=1.0
            )

    def _synchronize_raw_gradients(self) -> None:
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return
        world_size = torch.distributed.get_world_size()
        if world_size <= 1:
            return
        for gradients in (self.grad_direction, self.grad_interval):
            for idx, gradient in enumerate(gradients):
                if gradient is None:
                    gradient = torch.zeros_like(self.parameters[idx])
                    gradients[idx] = gradient
                torch.distributed.all_reduce(gradient, op=torch.distributed.ReduceOp.SUM)
                gradient.div_(world_size)

    def finalize(
        self,
        *,
        mode: CompensationMode = "bgc",
        eps: float = 1e-12,
        conflict_tol: float = 1e-8,
        collinear_tol: float = 1e-6,
        sync_distributed: bool = False,
    ) -> GradientStatistics:
        if self._finalized:
            raise RuntimeError("finalize() may only be called once per optimizer step.")
        if sync_distributed:
            self._synchronize_raw_gradients()

        combined, stats = combine_gradients(
            self.grad_direction,
            self.grad_interval,
            mode=mode,
            eps=eps,
            conflict_tol=conflict_tol,
            collinear_tol=collinear_tol,
        )
        stats = _unscale_statistics(stats, self._gradient_scale**2)

        for parameter, gradient in zip(self.parameters, combined):
            if gradient is None:
                continue
            gradient = gradient.detach()
            if parameter.grad is None:
                parameter.grad = gradient
            else:
                parameter.grad.add_(gradient)

        self.last_statistics = stats
        self._finalized = True
        return stats

    def snapshot_parameters(self) -> list[torch.Tensor]:
        return [parameter.detach().clone() for parameter in self.parameters]

    def compute_update_projections(
        self,
        parameter_snapshot: Sequence[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        if len(parameter_snapshot) != len(self.parameters):
            raise ValueError("parameter_snapshot must have one tensor per tracked parameter.")
        direction_projection = None
        interval_projection = None
        for parameter, before, direction_grad, interval_grad in zip(
            self.parameters,
            parameter_snapshot,
            self.grad_direction,
            self.grad_interval,
        ):
            delta = parameter.detach() - before
            if direction_grad is not None:
                value = (direction_grad.detach() * delta).sum()
                direction_projection = value if direction_projection is None else direction_projection + value
            if interval_grad is not None:
                value = (interval_grad.detach() * delta).sum()
                interval_projection = value if interval_projection is None else interval_projection + value
        zero = torch.zeros((), device=self.parameters[0].device, dtype=torch.float32)
        scale_squared = self._gradient_scale**2
        return {
            "gd_dot_delta_theta": (direction_projection / scale_squared) if direction_projection is not None else zero,
            "gi_dot_delta_theta": (interval_projection / scale_squared) if interval_projection is not None else zero,
        }
