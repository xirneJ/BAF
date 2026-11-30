import math

import pytest
import torch
from torch import nn

from src.training.gradient_compensation import (
    AdamUpdateMonitor,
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

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc", strategy="midpoint")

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


def test_lower_bound_strategy_stays_inside_both_feasible_intervals():
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(-0.5, 1.0)
    a = float(torch.dot(grad_d[0], grad_d[0]))
    b = float(torch.dot(grad_i[0], grad_i[0]))
    c = float(torch.dot(grad_d[0], grad_i[0]))
    delta = 0.1

    total, stats = combine_gradients(
        grad_d, grad_i, mode="bgc", strategy="lower_bound", delta_d=delta, delta_i=delta
    )

    lambda_d = float(stats.lambda_direction)
    lambda_i = float(stats.lambda_interval)
    assert stats.coefficients_feasible is True
    assert stats.update_skipped is False
    assert math.isclose(lambda_d, (-c / b) * (1 + delta), rel_tol=1e-12)
    assert math.isclose(lambda_i, (-c / a) * (1 + delta), rel_tol=1e-12)
    assert -c / b < lambda_d < a / (-c)
    assert -c / a < lambda_i < b / (-c)
    for combined in (grad_d[0] + lambda_d * grad_i[0], grad_i[0] + lambda_i * grad_d[0], total[0]):
        assert float(torch.dot(grad_d[0], combined)) > 0.0
        assert float(torch.dot(grad_i[0], combined)) > 0.0


def test_near_zero_negative_correlation_is_small_for_lower_bound_but_large_for_midpoint():
    tiny = 1e-6
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(-tiny, math.sqrt(1.0 - tiny * tiny))
    midpoint, midpoint_stats = combine_gradients(
        grad_d, grad_i, mode="bgc", strategy="midpoint"
    )
    lower, lower_stats = combine_gradients(
        grad_d, grad_i, mode="bgc", strategy="lower_bound", delta_d=0.1, delta_i=0.1
    )

    assert float(midpoint_stats.cosine) < 0.0
    assert float(midpoint_stats.lambda_direction) > 1e3
    assert float(lower_stats.lambda_direction) < 1e-5
    assert float(lower_stats.lambda_interval) < 1e-5
    assert torch.isfinite(midpoint[0]).all()
    assert torch.isfinite(lower[0]).all()


def test_strong_but_feasible_conflict_remains_inside_the_intervals():
    cosine = -0.95
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(cosine, math.sqrt(1.0 - cosine * cosine))
    a = float(torch.dot(grad_d[0], grad_d[0]))
    b = float(torch.dot(grad_i[0], grad_i[0]))
    c = float(torch.dot(grad_d[0], grad_i[0]))

    _total, stats = combine_gradients(
        grad_d, grad_i, mode="bgc", strategy="lower_bound", delta_d=0.01, delta_i=0.01
    )

    assert stats.conflict is True
    assert stats.coefficients_feasible is True
    assert -c / b < float(stats.lambda_direction) < a / (-c)
    assert -c / a < float(stats.lambda_interval) < b / (-c)


def test_lower_bound_delta_is_rejected_when_it_would_leave_the_feasible_interval():
    cosine = -0.999
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(cosine, math.sqrt(1.0 - cosine * cosine))

    total, stats = combine_gradients(
        grad_d, grad_i, mode="bgc", strategy="lower_bound", delta_d=0.1, delta_i=0.1
    )

    assert stats.conflict is True
    assert stats.coefficients_feasible is False
    assert stats.update_skipped is True
    torch.testing.assert_close(total[0], torch.zeros_like(total[0]))


def test_exactly_opposed_gradients_skip_update_instead_of_favoring_one_objective():
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(-2.0, 0.0)

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc")

    assert stats.conflict is True
    assert stats.opposed is True
    assert stats.update_skipped is True
    assert stats.coefficients_feasible is False
    torch.testing.assert_close(total[0], torch.zeros_like(total[0]))


def test_zero_gradient_is_finite_and_does_not_compensate():
    grad_d = _single_grad(0.0, 0.0)
    grad_i = _single_grad(2.0, -1.0)

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc")

    assert torch.isfinite(stats.cosine)
    assert torch.isfinite(stats.lambda_direction)
    assert torch.isfinite(stats.lambda_interval)
    assert stats.opposed is False
    assert stats.update_skipped is False
    torch.testing.assert_close(total[0], 0.5 * grad_i[0])


def test_one_near_zero_norm_is_treated_as_non_conflicting():
    grad_d = _single_grad(1e-30, 0.0)
    grad_i = _single_grad(1.0, 1.0)

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc")

    assert stats.conflict is False
    assert stats.update_skipped is False
    assert torch.isfinite(stats.cosine)
    assert torch.isfinite(stats.lambda_direction)
    assert torch.isfinite(stats.lambda_interval)
    assert torch.isfinite(total[0]).all()


def test_two_near_zero_norms_are_finite_and_skip_compensation():
    grad_d = _single_grad(1e-30, -1e-30)
    grad_i = _single_grad(-1e-30, 1e-30)

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc")

    assert stats.nonfinite is False
    assert stats.conflict is False
    assert float(stats.lambda_direction) == 0.0
    assert float(stats.lambda_interval) == 0.0
    assert torch.isfinite(total[0]).all()


def test_extremely_large_finite_gradients_produce_finite_combined_direction():
    grad_d = _single_grad(1e30, 0.0)
    grad_i = _single_grad(-5e29, 1e30)

    total, stats = combine_gradients(
        grad_d, grad_i, mode="bgc", strategy="lower_bound", delta_d=0.1, delta_i=0.1
    )

    assert stats.nonfinite is False
    assert stats.coefficients_feasible is True
    assert stats.update_skipped is False
    assert torch.isfinite(stats.dot)
    assert torch.isfinite(total[0]).all()


def test_midpoint_overflow_is_detected_and_replaced_by_finite_zero():
    grad_d = [torch.tensor([3.0e38, 0.0], dtype=torch.float32)]
    grad_i = [torch.tensor([-3.0e32, 3.0e38], dtype=torch.float32)]

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc", strategy="midpoint")

    assert stats.conflict is True
    assert stats.nonfinite is True
    assert stats.update_skipped is True
    torch.testing.assert_close(total[0], torch.zeros_like(total[0]))
    assert torch.isfinite(total[0]).all()


def test_nonfinite_gradients_are_flagged_and_do_not_produce_nan_update():
    grad_d = [torch.tensor([float("nan"), 1.0], dtype=torch.float64)]
    grad_i = [torch.tensor([1.0, float("inf")], dtype=torch.float64)]

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc")

    assert stats.nonfinite is True
    assert stats.update_skipped is True
    torch.testing.assert_close(total[0], torch.zeros_like(total[0]))
    assert torch.isfinite(total[0]).all()


def test_weighted_alphaflow_decomposition_matches_gradients_up_to_model_independent_constant():
    prediction = torch.tensor([0.3, -0.7, 1.1], dtype=torch.float64, requires_grad=True)
    velocity = torch.tensor([1.0, -0.2, 0.4], dtype=torch.float64)
    target = torch.tensor([0.5, 0.1, -0.3], dtype=torch.float64)
    weight = torch.tensor(0.7, dtype=torch.float64)

    total = weight * (prediction - target).square().sum()
    direction = weight * (prediction - velocity).square().sum()
    interval = 2 * weight * (velocity - target).dot(prediction)
    constant = weight * (target.square().sum() - velocity.square().sum())

    torch.testing.assert_close(total, direction + interval + constant)
    grad_total = torch.autograd.grad(total, prediction, retain_graph=True)[0]
    grad_terms = torch.autograd.grad(direction + interval, prediction)[0]
    torch.testing.assert_close(grad_total, grad_terms)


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


def test_accumulator_uses_accumulated_gradients_for_one_shared_lambda():
    parameter = nn.Parameter(torch.tensor([0.5, -0.25], dtype=torch.float64))
    accumulator = GradientCompensationAccumulator([parameter])

    # Constant per-microbatch gradients chosen so the accumulated gradients
    # conflict but are not collinear.
    grad_d_micro = (torch.tensor([1.0, 0.0], dtype=torch.float64), torch.tensor([0.5, -0.5], dtype=torch.float64))
    grad_i_micro = (torch.tensor([-0.2, 1.0], dtype=torch.float64), torch.tensor([-0.5, 0.2], dtype=torch.float64))
    for grad_d, grad_i in zip(grad_d_micro, grad_i_micro):
        accumulator.accumulate(grad_d @ parameter, grad_i @ parameter, scale=0.5)
    stats = accumulator.finalize(mode="bgc", strategy="lower_bound", delta_d=0.1, delta_i=0.1)

    gd = 0.5 * (grad_d_micro[0] + grad_d_micro[1])
    gi = 0.5 * (grad_i_micro[0] + grad_i_micro[1])
    expected, expected_stats = combine_gradients(
        [gd], [gi], mode="bgc", strategy="lower_bound", delta_d=0.1, delta_i=0.1
    )

    assert stats.coefficients_feasible is True
    torch.testing.assert_close(stats.lambda_direction, expected_stats.lambda_direction)
    torch.testing.assert_close(stats.lambda_interval, expected_stats.lambda_interval)
    torch.testing.assert_close(parameter.grad, expected[0])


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


def test_nonfinite_gradients_also_zero_joint_mode():
    grad_d = [torch.tensor([float("nan"), 1.0], dtype=torch.float64)]
    grad_i = [torch.tensor([1.0, float("inf")], dtype=torch.float64)]

    total, stats = combine_gradients(grad_d, grad_i, mode="joint")

    assert stats.nonfinite is True
    torch.testing.assert_close(total[0], torch.zeros_like(total[0]))


def test_accumulator_unscales_explicit_loss_scale_for_logging():
    parameter = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))
    accumulator = GradientCompensationAccumulator([parameter])
    accumulator.accumulate(
        (parameter - 2.0).square(),
        (parameter + 1.0).square(),
        scale=4.0,
    )
    stats = accumulator.finalize(mode="joint")

    # g_D=-4, g_I=2; with loss scale 4, the joint gradient is -4 and the
    # reported dot/norm values must be in unscaled objective units.
    torch.testing.assert_close(parameter.grad, torch.tensor([-4.0], dtype=torch.float64))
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


def test_adam_update_monitor_tracks_both_negative_projection_rate():
    monitor = AdamUpdateMonitor()

    first = monitor.update({
        "gd_dot_delta_theta": torch.tensor(-1.0),
        "gi_dot_delta_theta": torch.tensor(-2.0),
    })
    second = monitor.update({
        "gd_dot_delta_theta": torch.tensor(-1.0),
        "gi_dot_delta_theta": torch.tensor(2.0),
    })

    assert float(first["both_negative"]) == 1.0
    assert float(first["both_negative_rate"]) == 1.0
    assert float(first["monitored_updates"]) == 1.0
    assert float(second["both_negative"]) == 0.0
    assert float(second["both_negative_rate"]) == 0.5
    assert float(second["monitored_updates"]) == 2.0





def test_lower_bound_strategy_rejects_non_positive_delta():
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(-0.5, 1.0)

    with pytest.raises(ValueError, match="must be positive"):
        combine_gradients(
            grad_d, grad_i, mode="bgc", strategy="lower_bound", delta_d=0.0, delta_i=0.1
        )
