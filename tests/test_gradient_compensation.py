import math

import pytest
import torch
from torch import nn

from src.training.gradient_compensation import (
    AdamUpdateMonitor,
    GradientCompensationAccumulator,
    GradientCompensationMonitor,
    alphaflow_objective_values,
    combine_gradients,
    compute_gradient_statistics,
    objective_step_change_metrics,
)


def _single_grad(*values: float) -> list[torch.Tensor]:
    return [torch.tensor(values, dtype=torch.float64)]


def test_positive_gradient_correlation_uses_original_gradient_sum():
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(1.0, 1.0)

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc")

    assert stats.conflict is False
    assert stats.opposed is False
    assert float(stats.lambda_direction) == 0.0
    assert float(stats.lambda_interval) == 0.0
    torch.testing.assert_close(total[0], grad_d[0] + grad_i[0])


def test_orthogonal_gradients_use_original_gradient_sum():
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(0.0, 2.0)

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc")

    assert stats.conflict is False
    assert abs(float(stats.cosine)) < 1e-12
    torch.testing.assert_close(total[0], grad_d[0] + grad_i[0])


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
    assert stats.compensation_infeasible is True
    assert stats.fallback_to_original is True
    assert stats.coefficients_feasible is False
    assert stats.update_skipped is False
    torch.testing.assert_close(total[0], grad_d[0] + grad_i[0])


def test_exactly_opposed_gradients_fall_back_to_original_gradient():
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(-2.0, 0.0)

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc")

    assert stats.conflict is True
    assert stats.opposed is True
    assert stats.compensation_infeasible is True
    assert stats.fallback_to_original is True
    assert stats.update_skipped is False
    assert stats.coefficients_feasible is False
    torch.testing.assert_close(total[0], grad_d[0] + grad_i[0])


def test_zero_gradient_is_finite_and_does_not_compensate():
    grad_d = _single_grad(0.0, 0.0)
    grad_i = _single_grad(2.0, -1.0)

    total, stats = combine_gradients(grad_d, grad_i, mode="bgc")

    assert torch.isfinite(stats.cosine)
    assert torch.isfinite(stats.lambda_direction)
    assert torch.isfinite(stats.lambda_interval)
    assert stats.opposed is False
    assert stats.update_skipped is False
    torch.testing.assert_close(total[0], grad_i[0])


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
    # are g_D=-4 and g_I=2, so the original-scale joint direction is -2.
    torch.testing.assert_close(parameter.grad, torch.tensor([-2.0], dtype=torch.float64))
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

    # Raw gradients: g_D=-4, g_I=2.  The optimizer receives scaled original-sum
    # gradients; logged dot/norm statistics must be in unscaled units.
    torch.testing.assert_close(parameter.grad, torch.tensor([-16.0], dtype=torch.float64))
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

    # g_D=-4, g_I=2; with loss scale 4, the original-sum gradient is -8 and
    # the reported dot/norm values must be in unscaled objective units.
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
    torch.testing.assert_close(projections["parameter_update_norm"], torch.linalg.vector_norm(delta))
    torch.testing.assert_close(projections["parameter_update_max_abs"], delta.abs().max())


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


def test_gradient_compensation_monitor_tracks_cumulative_rates():
    monitor = GradientCompensationMonitor()
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(-0.5, 1.0)
    _, applied_stats = combine_gradients(
        grad_d, grad_i, mode="bgc", strategy="lower_bound", delta_d=0.1, delta_i=0.1
    )
    _, infeasible_stats = combine_gradients(
        _single_grad(1.0, 0.0),
        _single_grad(-0.999, math.sqrt(1.0 - 0.999**2)),
        mode="bgc",
        strategy="lower_bound",
        delta_d=0.1,
        delta_i=0.1,
    )
    _, no_conflict_stats = combine_gradients(
        _single_grad(1.0, 0.0), _single_grad(1.0, 1.0), mode="bgc"
    )

    first = monitor.update(applied_stats)
    second = monitor.update(infeasible_stats)
    third = monitor.update(no_conflict_stats)

    assert float(first["conflict_rate"]) == 1.0
    assert float(first["compensation_trigger_rate"]) == 1.0
    assert float(second["compensation_infeasible_rate"]) == 0.5
    assert float(second["fallback_rate"]) == 0.5
    assert float(third["conflict_rate"]) == pytest.approx(2.0 / 3.0)
    assert float(third["compensation_success_rate"]) == 0.5



def test_alphaflow_objective_values_and_step_change_metrics():
    prediction_before = torch.tensor([[0.2, -0.1], [1.0, 0.5]], dtype=torch.float64)
    prediction_after = torch.tensor([[0.1, -0.2], [0.8, 0.4]], dtype=torch.float64)
    velocity = torch.tensor([[1.0, 0.0], [-0.5, 0.5]], dtype=torch.float64)
    target = torch.tensor([[0.0, 1.0], [0.2, -0.3]], dtype=torch.float64)
    weight = torch.tensor([0.7, 1.3], dtype=torch.float64)

    before = alphaflow_objective_values(prediction_before, velocity, target, weight)
    after = alphaflow_objective_values(prediction_after, velocity, target, weight)
    metrics = objective_step_change_metrics(before, after)

    expected_direction = (
        weight * (prediction_before - velocity).square().flatten(1).mean(1)
    ).mean()
    torch.testing.assert_close(before["direction"], expected_direction)
    torch.testing.assert_close(metrics["direction_delta"], after["direction"] - before["direction"])
    assert torch.isfinite(metrics["direction_delta"])
    assert metrics["both_decreased"].ndim == 0


def test_joint_mode_matches_original_total_gradient():
    prediction = torch.tensor([0.4, -0.6], dtype=torch.float64, requires_grad=True)
    velocity = torch.tensor([1.0, -0.2], dtype=torch.float64)
    target = torch.tensor([0.1, 0.3], dtype=torch.float64)
    weight = torch.tensor(0.9, dtype=torch.float64)

    loss_direction = weight * (prediction - velocity).square().sum()
    loss_interval = 2 * weight * (velocity - target).dot(prediction)
    loss_total = weight * (prediction - target).square().sum()
    grad_direction = torch.autograd.grad(loss_direction, prediction, retain_graph=True)[0]
    grad_interval = torch.autograd.grad(loss_interval, prediction, retain_graph=True)[0]
    grad_total = torch.autograd.grad(loss_total, prediction)[0]

    combined_joint, _ = combine_gradients([grad_direction], [grad_interval], mode="joint")

    torch.testing.assert_close(combined_joint[0], grad_total)


def test_adamw_uses_bgc_gradient_and_projects_both_objectives():
    parameter = nn.Parameter(torch.tensor([0.25, -0.5], dtype=torch.float64))
    optimizer = torch.optim.AdamW([parameter], lr=0.01, weight_decay=0.01)
    grad_d = torch.tensor([1.0, 0.0], dtype=torch.float64)
    grad_i = torch.tensor([-0.2, 1.0], dtype=torch.float64)
    accumulator = GradientCompensationAccumulator([parameter])
    accumulator.accumulate(grad_d @ parameter, grad_i @ parameter)
    accumulator.finalize(mode="bgc", strategy="lower_bound", delta_d=0.1, delta_i=0.1)
    snapshot = accumulator.snapshot_parameters()
    optimizer.step()

    projections = accumulator.compute_update_projections(snapshot)
    assert torch.isfinite(parameter).all()
    assert float(projections["parameter_update_norm"]) > 0.0
    assert torch.isfinite(projections["gd_dot_delta_theta"])
    assert torch.isfinite(projections["gi_dot_delta_theta"])


def test_gradient_clipping_can_be_applied_to_bgc_gradient():
    parameter = nn.Parameter(torch.tensor([0.0, 0.0], dtype=torch.float64))
    accumulator = GradientCompensationAccumulator([parameter])
    accumulator.accumulate(-10.0 * parameter[0], -5.0 * parameter[0] - parameter[1])
    accumulator.finalize(mode="joint")
    norm = torch.nn.utils.clip_grad_norm_([parameter], max_norm=0.1)

    assert torch.isfinite(norm)
    assert float(torch.linalg.vector_norm(parameter.grad)) <= 0.100001


def test_bgc_monitoring_does_not_change_model_state_dict():
    model = nn.Linear(2, 2)
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    accumulator = GradientCompensationAccumulator(list(model.parameters()))
    outputs = model(torch.ones(3, 2))
    loss_direction = outputs.square().mean()
    loss_interval = outputs.sum()
    accumulator.accumulate(loss_direction, loss_interval)
    accumulator.finalize(mode="joint")

    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])


@pytest.mark.parametrize(
    "cosine, expected",
    [
        (-0.90, (True, True, False)),
        (-0.95, (True, True, False)),
        (-0.98, (True, False, False)),
        (-0.995, (True, False, False)),
    ],
)
def test_delta_feasibility_thresholds(cosine, expected):
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(cosine, math.sqrt(1.0 - cosine * cosine))
    results = []
    for delta in (0.01, 0.1, 0.5):
        _total, stats = combine_gradients(
            grad_d,
            grad_i,
            mode="bgc",
            strategy="lower_bound",
            delta_d=delta,
            delta_i=delta,
        )
        results.append(stats.coefficients_feasible)
    assert tuple(results) == expected


def test_max_abs_cosine_gate_falls_back_when_conflict_is_too_strong():
    cosine = -0.8
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(cosine, math.sqrt(1.0 - cosine * cosine))

    # Without the gate this is feasible for delta=0.5 (feasible up to |cos|=0.816).
    _plain, plain_stats = combine_gradients(
        grad_d, grad_i, mode="bgc", strategy="lower_bound", delta_d=0.5, delta_i=0.5
    )
    gated_total, gated_stats = combine_gradients(
        grad_d,
        grad_i,
        mode="bgc",
        strategy="lower_bound",
        delta_d=0.5,
        delta_i=0.5,
        max_abs_cosine=0.7,
    )

    assert plain_stats.compensation_applied is True
    assert gated_stats.conflict is True
    assert gated_stats.compensation_applied is False
    assert gated_stats.fallback_to_original is True
    torch.testing.assert_close(gated_total[0], grad_d[0] + grad_i[0])


def test_max_abs_cosine_gate_keeps_compensation_for_mild_conflicts():
    cosine = -0.5
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(cosine, math.sqrt(1.0 - cosine * cosine))

    total, stats = combine_gradients(
        grad_d,
        grad_i,
        mode="bgc",
        strategy="lower_bound",
        delta_d=0.1,
        delta_i=0.1,
        max_abs_cosine=0.7,
    )

    assert stats.compensation_applied is True
    assert stats.fallback_to_original is False
    assert not torch.allclose(total[0], grad_d[0] + grad_i[0])


def test_max_abs_cosine_must_be_a_probability():
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(-0.5, 1.0)

    with pytest.raises(ValueError, match="max_abs_cosine"):
        combine_gradients(grad_d, grad_i, mode="bgc", max_abs_cosine=1.5)


def test_progress_guard_keeps_both_objectives_above_floor():
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(-0.5, math.sqrt(0.75))  # cos = -0.5, a = b = 1, c = -0.5
    floor = 0.5

    total, stats = combine_gradients(
        grad_d,
        grad_i,
        mode="bgc",
        strategy="progress_guard",
        delta_d=0.1,
        delta_i=0.1,
        progress_floor=floor,
    )

    assert stats.compensation_applied is True
    assert stats.fallback_to_original is False
    lambda_d = float(stats.lambda_direction)
    lambda_i = float(stats.lambda_interval)
    direction = grad_d[0] + lambda_i * grad_i[0] + grad_i[0] + lambda_d * grad_d[0]
    assert float(torch.dot(grad_d[0], direction)) >= floor * 1.0 - 1e-9
    assert float(torch.dot(grad_i[0], direction)) >= floor * 1.0 - 1e-9
    torch.testing.assert_close(total[0], direction)


def test_progress_guard_falls_back_when_floor_is_unreachable():
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(-0.99, math.sqrt(1.0 - 0.99 * 0.99))

    total, stats = combine_gradients(
        grad_d,
        grad_i,
        mode="bgc",
        strategy="progress_guard",
        delta_d=0.1,
        delta_i=0.1,
        progress_floor=0.9,
    )

    assert stats.compensation_applied is False
    assert stats.fallback_to_original is True
    torch.testing.assert_close(total[0], grad_d[0] + grad_i[0])


def test_progress_floor_must_be_a_probability():
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(-0.5, 1.0)

    with pytest.raises(ValueError, match="progress_floor"):
        combine_gradients(grad_d, grad_i, mode="bgc", progress_floor=1.5)


def test_progress_guard_handles_narrow_feasible_intervals():
    # ||g_D||=1.6, ||g_I||=0.3, cos=-0.95: the feasible lambda interval is very
    # narrow (and would be empty with a naive relative-scaling interior), but a
    # small progress floor is still reachable, so compensation must be applied.
    grad_d = _single_grad(1.6, 0.0)
    grad_i = _single_grad(-0.95 * 0.3, 0.3 * math.sqrt(1.0 - 0.95 * 0.95))

    total, stats = combine_gradients(
        grad_d,
        grad_i,
        mode="bgc",
        strategy="progress_guard",
        delta_d=0.1,
        delta_i=0.1,
        progress_floor=0.01,
    )

    assert stats.compensation_applied is True
    assert stats.fallback_to_original is False
    direction = total[0]
    assert float(torch.dot(grad_d[0], direction)) > 0.0
    assert float(torch.dot(grad_i[0], direction)) > 0.0


def test_progress_guard_rejects_delta_above_half():
    grad_d = _single_grad(1.0, 0.0)
    grad_i = _single_grad(-0.5, 1.0)

    with pytest.raises(ValueError, match="0.5"):
        combine_gradients(
            grad_d, grad_i, mode="bgc", strategy="progress_guard", delta_d=0.6, delta_i=0.6
        )
