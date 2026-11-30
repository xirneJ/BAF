import math

import pytest
import torch
from torch import nn

from src.training.gradient_compensation import (
    GradientCompensationAccumulator,
    combine_gradients,
    compute_gradient_statistics,
)


def _single_grad(*values: float) -> list[torch.Tensor]:
    return [torch.tensor(values, dtype=torch.float64)]


def test_positive_gradient_correlation_uses_uncompensated_average():
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(1.0, 1.0)

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc")

    assert stats.conflict is False
    assert stats.opposed is False
    assert float(stats.lambda_direction) == 0.0
    assert float(stats.lambda_interval) == 0.0
    torch.testing.assert_close(total[0], 0.5 * (grad_d[0] + grad_i[0]))


def test_orthogonal_gradients_use_uncompensated_average():
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(0.0, 2.0)

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc")

    assert stats.conflict is False
    assert abs(float(stats.cosine)) < 1e-12
    torch.testing.assert_close(total[0], 0.5 * (grad_d[0] + grad_i[0]))


def test_conflicting_gradients_choose_midpoints_inside_both_feasible_intervals():
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(-0.5, 1.0)
    a = float(torch.dot(grad_d[0], grad_d[0]))
    b = float(torch.dot(grad_i[0], grad_i[0]))
    c = float(torch.dot(grad_d[0], grad_i[0]))

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc")

    lambda_d = float(stats.lambda_direction)
    lambda_i = float(stats.lambda_interval)
    assert stats.conflict is True
    assert stats.opposed is False
    assert -c / b < lambda_d < a / (-c)
    assert -c / a < lambda_i < b / (-c)
    assert math.isclose(lambda_d, 0.5 * (-c / b + a / (-c)), rel_tol=1e-12)
    assert math.isclose(lambda_i, 0.5 * (-c / a + b / (-c)), rel_tol=1e-12)

    direction_d = grad_d[0] + lambda_d * grad_i[0]
    direction_i = grad_i[0] + lambda_i * grad_d[0]
    for combined in (direction_d, direction_i, total[0]):
        assert float(torch.dot(grad_d[0], combined)) > 0.0
        assert float(torch.dot(grad_i[0], combined)) > 0.0


def test_exactly_opposed_gradients_skip_update_instead_of_favoring_one_objective():
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(-2.0, 0.0)

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc")

    assert stats.conflict is True
    assert stats.opposed is True
    torch.testing.assert_close(total[0], torch.zeros_like(total[0]))


def test_zero_gradient_is_finite_and_does_not_compensate():
    grad_d = _single_grad(0.0, 0.0)
    grad_i = _single_grad(2.0, -1.0)

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc")

    assert torch.isfinite(stats.cosine)
    assert torch.isfinite(stats.lambda_direction)
    assert torch.isfinite(stats.lambda_interval)
    assert stats.opposed is False
    torch.testing.assert_close(total[0], 0.5 * grad_i[0])


def test_statistics_match_flattened_gradient_identities():
    grad_d = [torch.randn(3, 2, dtype=torch.float64), torch.randn(4, dtype=torch.float64)]
    grad_i = [torch.randn(3, 2, dtype=torch.float64), torch.randn(4, dtype=torch.float64)]

    stats = compute_gradient_statistics(grad_d, grad_i)

    flat_d = torch.cat([g.reshape(-1) for g in grad_d])
    flat_i = torch.cat([g.reshape(-1) for g in grad_i])
    torch.testing.assert_close(stats.dot, torch.dot(flat_d, flat_i))
    torch.testing.assert_close(stats.norm_direction, torch.linalg.vector_norm(flat_d))
    torch.testing.assert_close(stats.norm_interval, torch.linalg.vector_norm(flat_i))


def test_two_objective_accumulator_updates_once_and_decreases_both_conflicting_losses():
    parameter = nn.Parameter(torch.tensor([0.0, 0.0], dtype=torch.float64))
    optimizer = torch.optim.SGD([parameter], lr=0.1)

    def losses_at_current_parameter():
        # Constant gradients (1, 0) and (-0.5, 1), with a conflict angle > 90 degrees.
        loss_d = -parameter[0]
        loss_i = 0.5 * parameter[0] - parameter[1]
        return loss_d, loss_i

    before_d, before_i = losses_at_current_parameter()
    accumulator = GradientCompensationAccumulator([parameter])
    loss_d, loss_i = losses_at_current_parameter()
    accumulator.accumulate(loss_d, loss_i)
    accumulator.finalize(mode="bgc")
    optimizer.step()

    after_d, after_i = losses_at_current_parameter()
    assert after_d < before_d
    assert after_i < before_i


def test_two_objective_accumulator_combines_microbatches_before_one_finalize():
    parameter = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))
    accumulator = GradientCompensationAccumulator([parameter])

    for _ in range(2):
        accumulator.accumulate(
            0.5 * (parameter - 2.0).square(),
            0.5 * (parameter + 1.0).square(),
        )
    accumulator.finalize(mode="joint")

    # Raw gradients per half-batch are g_D=-4 and g_I=2; their weighted sums
    # are g_D=-4 and g_I=2, so the joint direction is (g_D+g_I)/2 = -1.
    torch.testing.assert_close(parameter.grad, torch.tensor([-1.0], dtype=torch.float64))
    with pytest.raises(RuntimeError, match="only be called once"):
        accumulator.finalize(mode="joint")


class _FakeGradScaler:
    def __init__(self, scale: float):
        self._scale = scale

    def get_scale(self) -> float:
        return self._scale

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss * self._scale


def test_accumulator_keeps_amp_gradient_scaled_but_logs_unscaled_statistics():
    parameter = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))
    scale = 8.0
    accumulator = GradientCompensationAccumulator([parameter])
    accumulator.accumulate(
        (parameter - 2.0).square(),
        (parameter + 1.0).square(),
        grad_scaler=_FakeGradScaler(scale),
    )
    stats = accumulator.finalize(mode="joint")

    # Raw gradients: g_D=-4, g_I=2.  The optimizer receives scaled gradients;
    # logged dot/norm statistics must be in unscaled objective units.
    torch.testing.assert_close(parameter.grad, torch.tensor([-8.0], dtype=torch.float64))
    torch.testing.assert_close(stats.dot, torch.tensor(-8.0, dtype=torch.float64))
    torch.testing.assert_close(stats.norm_direction, torch.tensor(4.0, dtype=torch.float64))
    torch.testing.assert_close(stats.norm_interval, torch.tensor(2.0, dtype=torch.float64))


def test_actual_parameter_update_projections_use_adam_style_step():
    parameter = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    optimizer = torch.optim.Adam([parameter], lr=0.05)

    accumulator = GradientCompensationAccumulator([parameter])
    accumulator.accumulate((parameter - 3.0).square(), (parameter + 2.0).square())
    accumulator.finalize(mode="joint")
    snapshot = accumulator.snapshot_parameters()
    optimizer.step()

    projections = accumulator.compute_update_projections(snapshot)
    delta = parameter.detach() - snapshot[0]
    gd = accumulator.grad_direction[0]
    gi = accumulator.grad_interval[0]
    torch.testing.assert_close(projections["gd_dot_delta_theta"], torch.dot(gd, delta))
    torch.testing.assert_close(projections["gi_dot_delta_theta"], torch.dot(gi, delta))
