import math

import pytest
import torch
from torch import nn

from src.training import gradient_compensation as gc_module
from src.training.gradient_compensation import (
    GradientCompensationAccumulator,
    _solve_progress_guard_qp,
    combine_gradients,
    compute_gradient_statistics,
)


def _grads(gd, gi):
    return (
        [torch.tensor(gd, dtype=torch.float64)],
        [torch.tensor(gi, dtype=torch.float64)],
    )


def _stats(strategy: str, delta: float = 0.1):
    gd, gi = _grads([1.0, 0.0], [-0.5, 1.0])
    return compute_gradient_statistics(gd, gi, strategy=strategy, delta_d=delta, delta_i=delta)


def test_unprotected_uses_scaled_increment_basis():
    stats = _stats("unprotected")
    gd, gi = _grads([1.0, 0.0], [-0.5, 1.0])
    a = float((gd[0] * gd[0]).sum())
    b = float((gi[0] * gi[0]).sum())
    c = float((gd[0] * gi[0]).sum())

    assert stats.conflict is True
    assert stats.compensation_applied is True
    assert math.isclose(float(stats.lambda_direction), (-c / b) * 1.1, rel_tol=1e-12)
    assert math.isclose(float(stats.lambda_interval), (-c / a) * 1.1, rel_tol=1e-12)


def test_lb_clip_clips_raw_coefficients_into_feasible_box():
    gd, gi = _grads([1.0, 0.0], [-0.99, math.sqrt(1.0 - 0.99**2)])
    stats = compute_gradient_statistics(
        gd, gi, strategy="lb_clip", delta_d=0.5, delta_i=0.5
    )

    a = float((gd[0] * gd[0]).sum())
    b = float((gi[0] * gi[0]).sum())
    c = float((gd[0] * gi[0]).sum())
    lower_d = -c / b
    upper_d = a / (-c)
    lower_i = -c / a
    upper_i = b / (-c)

    assert stats.coefficient_clipped is True
    assert lower_d <= float(stats.lambda_direction) <= upper_d
    assert lower_i <= float(stats.lambda_interval) <= upper_i
    assert float(stats.lambda_direction) < float(stats.raw_lambda_direction)
    assert float(stats.lambda_interval) < float(stats.raw_lambda_interval)


def test_progress_guard_qp_returns_feasible_progress():
    for strategy, kappa in (
        ("progress_guard_qp_020", 0.2),
        ("progress_guard_qp_050", 0.5),
    ):
        gd, gi = _grads([1.0, 0.0], [-0.5, 1.0])
        stats = compute_gradient_statistics(
            gd, gi, strategy=strategy, delta_d=0.1, delta_i=0.1
        )
        total, _ = combine_gradients(
            gd, gi, mode="bgc", strategy=strategy, delta_d=0.1, delta_i=0.1
        )

        a = float((gd[0] * gd[0]).sum())
        b = float((gi[0] * gi[0]).sum())
        p_d = float((gd[0] * total[0]).sum()) / a
        p_i = float((gi[0] * total[0]).sum()) / b

        assert stats.pg_feasible is True
        assert p_d >= kappa - 1e-9
        assert p_i >= kappa - 1e-9


def test_progress_guard_qp_empty_set_falls_back():
    gd, gi = _grads([1.0, 0.0], [-0.99, math.sqrt(1.0 - 0.99**2)])
    stats = compute_gradient_statistics(
        gd, gi, strategy="progress_guard_qp_050", delta_d=0.1, delta_i=0.1
    )

    assert stats.pg_feasible is False
    assert stats.pg_status == "infeasible"
    assert stats.compensation_infeasible is True
    assert stats.compensation_applied is False
    assert stats.fallback_to_original is True
    assert float(stats.lambda_direction) == 0.0


def test_progress_guard_qp_degenerate_singleton_feasible_set():
    for kappa in (0.2, 0.5):
        r = (-kappa + math.sqrt(kappa * kappa + 4.0)) / 2.0
        solution = _solve_progress_guard_qp(
            1.0, 1.0, -r, kappa=kappa, delta_d=0.1, delta_i=0.1
        )
        assert solution.status == "feasible"
        q_d, q_i = solution.q_direction, solution.q_interval
        assert q_d is not None and q_i is not None
        assert q_d == pytest.approx(1.0 / (r * r), rel=1e-9)
        assert q_i == pytest.approx(1.0 / (r * r), rel=1e-9)


def test_progress_guard_qp_boundary_projection_when_raw_proposal_is_outside():
    c = -0.9
    qmax = 1.0 / (c * c)
    solution = _solve_progress_guard_qp(
        1.0, 1.0, c, kappa=0.2, delta_d=2.0, delta_i=2.0
    )
    assert solution.status == "feasible"
    q_d, q_i = solution.q_direction, solution.q_interval
    assert q_d is not None and q_i is not None
    assert 1.0 <= q_d <= qmax + 1e-9
    assert 1.0 <= q_i <= qmax + 1e-9

    lambda_d0 = -c
    lambda_i0 = -c
    p_d = 1.0 + lambda_i0 * (q_i - 1.0 - lambda_d0 * q_d)
    p_i = 1.0 + lambda_d0 * (q_d - 1.0 - lambda_i0 * q_i)
    assert p_d >= 0.2 - 1e-9
    assert p_i >= 0.2 - 1e-9


def test_progress_guard_qp_deterministic():
    gd, gi = _grads([1.0, 0.0], [-0.5, 1.0])
    first = compute_gradient_statistics(
        gd, gi, strategy="progress_guard_qp_050", delta_d=0.1, delta_i=0.1
    )
    second = compute_gradient_statistics(
        gd, gi, strategy="progress_guard_qp_050", delta_d=0.1, delta_i=0.1
    )
    assert float(first.lambda_direction) == float(second.lambda_direction)
    assert float(first.lambda_interval) == float(second.lambda_interval)


def test_gate_070_triggers_on_negative_conflict_and_falls_back():
    gd, gi = _grads([1.0, 0.0], [-0.8, 0.6])
    total, stats = combine_gradients(
        gd, gi, mode="bgc", strategy="gate_070", delta_d=0.1, delta_i=0.1
    )

    assert stats.gate_triggered is True
    assert stats.gate_changed_output is True
    assert stats.compensation_applied is False
    torch.testing.assert_close(total[0], gd[0] + gi[0])


def test_gate_070_positive_similarity_marks_trigger_but_does_not_change_sum():
    gd, gi = _grads([1.0, 0.0], [0.8, 0.6])
    total, stats = combine_gradients(
        gd, gi, mode="bgc", strategy="gate_070", delta_d=0.1, delta_i=0.1
    )

    assert stats.conflict is False
    assert stats.gate_triggered is True
    assert stats.gate_changed_output is False
    torch.testing.assert_close(total[0], gd[0] + gi[0])


def test_gate_070_does_not_trigger_below_threshold():
    gd, gi = _grads([1.0, 0.0], [-0.5, 1.0])
    total, stats = combine_gradients(
        gd, gi, mode="bgc", strategy="gate_070", delta_d=0.1, delta_i=0.1
    )

    assert stats.gate_triggered is False
    assert stats.compensation_applied is True
    expected, _ = combine_gradients(
        gd, gi, mode="bgc", strategy="unprotected", delta_d=0.1, delta_i=0.1
    )
    torch.testing.assert_close(total[0], expected[0])


def test_zero_gradients_fall_back_for_new_strategies():
    for strategy in (
        "unprotected",
        "lb_clip",
        "progress_guard_qp_020",
        "progress_guard_qp_050",
        "gate_070",
    ):
        gd, gi = _grads([0.0, 0.0], [0.0, 0.0])
        total, stats = combine_gradients(
            gd, gi, mode="bgc", strategy=strategy, delta_d=0.1, delta_i=0.1
        )
        assert stats.conflict is False
        assert stats.compensation_applied is False
        torch.testing.assert_close(total[0], gd[0] + gi[0])


def test_nonfinite_gradients_fall_back_for_new_strategies():
    for strategy in (
        "unprotected",
        "lb_clip",
        "progress_guard_qp_020",
        "progress_guard_qp_050",
        "gate_070",
    ):
        gd, gi = _grads([math.nan, 0.0], [-0.5, 1.0])
        total, stats = combine_gradients(
            gd, gi, mode="bgc", strategy=strategy, delta_d=0.1, delta_i=0.1
        )
        assert stats.nonfinite is True
        assert stats.compensation_applied is False
        torch.testing.assert_close(total[0], torch.zeros_like(total[0]))


def test_new_strategies_are_reachable_through_accumulator_finalize():
    theta = nn.Parameter(torch.tensor([0.3, -0.4], dtype=torch.float64))
    for strategy in (
        "unprotected",
        "lb_clip",
        "progress_guard_qp_020",
        "progress_guard_qp_050",
        "gate_070",
    ):
        local_theta = nn.Parameter(theta.detach().clone())
        accumulator = GradientCompensationAccumulator([local_theta])
        prediction = local_theta.square()
        loss_direction = prediction.sum()
        loss_interval = (2.0 * prediction).sum()
        accumulator.accumulate(loss_direction, loss_interval)
        stats = accumulator.finalize(
            mode="bgc",
            strategy=strategy,
            delta_d=0.1,
            delta_i=0.1,
            sync_distributed=False,
        )
        assert stats.strategy == strategy
        assert local_theta.grad is not None


def test_progress_guard_qmax_intermediate_overflow_but_finite_result():
    solution = _solve_progress_guard_qp(
        1e200, 1e200, -1e199, kappa=0.2, delta_d=0.1, delta_i=0.1
    )
    assert solution.status == "feasible"
    assert solution.q_direction == pytest.approx(1.1, rel=1e-12)
    assert solution.q_interval == pytest.approx(1.1, rel=1e-12)


def test_progress_guard_huge_qmax_is_feasible_and_deterministic():
    first = _solve_progress_guard_qp(
        1.0, 1.0, -1e-6, kappa=0.2, delta_d=0.1, delta_i=0.1
    )
    second = _solve_progress_guard_qp(
        1.0, 1.0, -1e-6, kappa=0.2, delta_d=0.1, delta_i=0.1
    )
    assert first.status == "feasible"
    assert second.status == "feasible"
    assert first.q_direction == second.q_direction
    assert first.q_interval == second.q_interval


def test_progress_guard_distinguishes_empty_invalid_and_numerical_failure():
    empty = _solve_progress_guard_qp(
        1.0, 1.0, -0.99, kappa=0.5, delta_d=0.1, delta_i=0.1
    )
    invalid = _solve_progress_guard_qp(
        1.0, 1.0, 0.1, kappa=0.2, delta_d=0.1, delta_i=0.1
    )
    numerical = _solve_progress_guard_qp(
        1.0, 1.0, -1e-200, kappa=0.2, delta_d=0.1, delta_i=0.1
    )
    nonfinite = _solve_progress_guard_qp(
        math.inf, 1.0, -0.1, kappa=0.2, delta_d=0.1, delta_i=0.1
    )

    assert empty.status == "infeasible"
    assert invalid.status == "invalid_input"
    assert numerical.status == "numerical_failure"
    assert nonfinite.status == "invalid_input"


def test_unprotected_reports_lb_feasibility_not_applicable():
    gd, gi = _grads([1.0, 0.0], [-0.99, math.sqrt(1.0 - 0.99**2)])
    stats = compute_gradient_statistics(
        gd, gi, strategy="unprotected", delta_d=0.5, delta_i=0.5
    )

    assert stats.coefficients_finite is True
    assert stats.lb_feasibility_applicable is False
    assert stats.lb_interval_feasible is None
    assert stats.coefficients_feasible is False


def test_new_strategy_mismatched_delta_is_rejected():
    gd, gi = _grads([1.0, 0.0], [-0.5, 1.0])
    with pytest.raises(ValueError, match="delta_d == delta_i"):
        compute_gradient_statistics(
            gd, gi, strategy="unprotected", delta_d=0.1, delta_i=0.2
        )


def test_new_strategy_rejects_legacy_max_abs_cosine():
    gd, gi = _grads([1.0, 0.0], [-0.5, 1.0])
    with pytest.raises(ValueError, match="legacy max_abs_cosine"):
        compute_gradient_statistics(
            gd,
            gi,
            strategy="progress_guard_qp_020",
            delta_d=0.1,
            delta_i=0.1,
            max_abs_cosine=0.5,
        )


def test_legacy_strategy_still_accepts_max_abs_cosine():
    gd, gi = _grads([1.0, 0.0], [-0.5, 1.0])
    total, stats = combine_gradients(
        gd,
        gi,
        mode="bgc",
        strategy="lower_bound",
        delta_d=0.1,
        delta_i=0.1,
        max_abs_cosine=0.1,
    )
    assert stats.fallback_to_original is True
    torch.testing.assert_close(total[0], gd[0] + gi[0])


def test_public_gradient_stats_overflow_returns_nonfinite_without_nan():
    gd, gi = _grads([1e200, 0.0], [-1e200, 0.0])
    total, stats = combine_gradients(
        gd,
        gi,
        mode="bgc",
        strategy="progress_guard_qp_020",
        delta_d=0.1,
        delta_i=0.1,
    )

    assert stats.nonfinite is True
    assert stats.update_skipped is True
    assert stats.compensation_applied is False
    assert stats.compensation_infeasible is False
    assert stats.combined_finite is False
    assert stats.coefficients_finite is False
    assert stats.coefficients_feasible is False
    assert stats.lb_feasibility_applicable is False
    assert stats.lb_interval_feasible is None
    assert torch.isfinite(total[0]).all()


def test_nonfinite_final_merge_does_not_overwrite_pg_solver_diagnostics(monkeypatch):
    gd, gi = _grads([1.0, 0.0], [-0.5, 1.0])

    def fake_combine(*args, **kwargs):
        direction = args[0]
        return torch.full_like(direction, float("inf"))

    monkeypatch.setattr(gc_module, "_combine_pair", fake_combine)
    total, stats = combine_gradients(
        gd,
        gi,
        mode="bgc",
        strategy="progress_guard_qp_020",
        delta_d=0.1,
        delta_i=0.1,
    )

    assert stats.pg_feasible is True
    assert stats.pg_status == "feasible"
    assert stats.coefficients_finite is True
    assert stats.lb_feasibility_applicable is True
    assert stats.lb_interval_feasible is True
    assert stats.combined_finite is False
    assert stats.nonfinite is True
    assert stats.update_skipped is True
    assert torch.isfinite(total[0]).all()


def test_public_gradient_stats_tiny_and_huge_boundaries():
    tiny_d, tiny_i = _grads([1e-30, -1e-30], [-1e-30, 1e-30])
    tiny_total, tiny_stats = combine_gradients(
        tiny_d, tiny_i, mode="bgc", strategy="progress_guard_qp_020",
        delta_d=0.1, delta_i=0.1,
    )
    assert tiny_stats.nonfinite is False
    assert tiny_stats.conflict is False
    assert tiny_stats.combined_finite is True
    assert torch.isfinite(tiny_total[0]).all()

    huge_d, huge_i = _grads([1e200, 0.0], [-1e200, 0.0])
    huge_total, huge_stats = combine_gradients(
        huge_d, huge_i, mode="bgc", strategy="progress_guard_qp_020",
        delta_d=0.1, delta_i=0.1,
    )
    assert huge_stats.nonfinite is True
    assert huge_stats.combined_finite is False
    assert huge_stats.update_skipped is True
    assert torch.isfinite(huge_total[0]).all()


def test_compensation_infeasible_is_false_for_gate_and_numerical_like_paths():
    gd, gi = _grads([1.0, 0.0], [-0.8, 0.6])
    _, gate_stats = combine_gradients(
        gd,
        gi,
        mode="bgc",
        strategy="gate_070",
        delta_d=0.1,
        delta_i=0.1,
    )
    assert gate_stats.gate_triggered is True
    assert gate_stats.compensation_infeasible is False


def test_new_strategies_require_bgc_mode():
    gd, gi = _grads([1.0, 0.0], [-0.5, 1.0])
    for strategy in (
        "unprotected",
        "lb_clip",
        "progress_guard_qp_020",
        "progress_guard_qp_050",
        "gate_070",
    ):
        with pytest.raises(ValueError, match="requires mode='bgc'"):
            combine_gradients(
                gd,
                gi,
                mode="joint",
                strategy=strategy,
                delta_d=0.1,
                delta_i=0.1,
            )
