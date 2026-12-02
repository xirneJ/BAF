"""Conflict-aware gradient combination for two shared-parameter objectives.

The module performs only first-order autograd.  It computes both gradients at
the current parameter state, combines them into one update direction, and
leaves the optimizer itself unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import torch

CompensationMode = Literal["direction", "interval", "joint", "bgc"]
CompensationStrategy = Literal[
    "midpoint",
    "lower_bound",
    "progress_guard",
    "unprotected",
    "lb_clip",
    "progress_guard_qp_020",
    "progress_guard_qp_050",
    "gate_070",
]

PGStatus = Literal["feasible", "infeasible", "invalid_input", "numerical_failure"]

NEW_STRATEGIES = frozenset(
    {
        "unprotected",
        "lb_clip",
        "progress_guard_qp_020",
        "progress_guard_qp_050",
        "gate_070",
    }
)

GATE_OUTPUT_ATOL = 1e-12
GATE_OUTPUT_RTOL = 1e-9


@dataclass(frozen=True)
class ProgressGuardResult:
    q_direction: float | None
    q_interval: float | None
    status: PGStatus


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
    nonfinite: bool
    coefficients_feasible: bool
    update_skipped: bool
    compensation_applied: bool
    compensation_infeasible: bool
    fallback_to_original: bool
    strategy: str
    raw_lambda_direction: torch.Tensor | None = None
    raw_lambda_interval: torch.Tensor | None = None
    coefficient_clipped: bool = False
    coefficients_finite: bool = False
    lb_feasibility_applicable: bool = False
    lb_interval_feasible: bool | None = None
    gate_triggered: bool = False
    gate_changed_output: bool = False
    pg_feasible: bool | None = None
    pg_status: str = ""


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


def _reference_tensor(
    grad_direction: Sequence[torch.Tensor | None],
    grad_interval: Sequence[torch.Tensor | None],
) -> torch.Tensor | None:
    return next((grad for grad in (*grad_direction, *grad_interval) if grad is not None), None)


def _zero_scalar(reference: torch.Tensor | None) -> torch.Tensor:
    if reference is None:
        return torch.zeros((), dtype=torch.float64)
    return torch.zeros((), dtype=torch.float64, device=reference.device)


def _has_nonfinite_gradient(
    grad_direction: Sequence[torch.Tensor | None],
    grad_interval: Sequence[torch.Tensor | None],
) -> bool:
    return any(
        grad is not None and not bool(torch.isfinite(grad).all())
        for grad in (*grad_direction, *grad_interval)
    )


def _zero_statistics(
    reference: torch.Tensor | None,
    *,
    strategy: str,
    conflict: bool,
    opposed: bool,
    nonfinite: bool,
    coefficients_feasible: bool,
    update_skipped: bool,
    compensation_applied: bool = False,
    compensation_infeasible: bool = False,
    fallback_to_original: bool = False,
    dot: torch.Tensor | None = None,
    norm_direction: torch.Tensor | None = None,
    norm_interval: torch.Tensor | None = None,
    cosine: torch.Tensor | None = None,
    raw_lambda_direction: torch.Tensor | None = None,
    raw_lambda_interval: torch.Tensor | None = None,
    coefficient_clipped: bool = False,
    coefficients_finite: bool = False,
    lb_feasibility_applicable: bool = False,
    lb_interval_feasible: bool | None = None,
    gate_triggered: bool = False,
    gate_changed_output: bool = False,
    pg_feasible: bool | None = None,
    pg_status: str = "",
) -> GradientStatistics:
    zero = _zero_scalar(reference)
    return GradientStatistics(
        dot=zero.clone() if dot is None else dot,
        norm_direction=zero.clone() if norm_direction is None else norm_direction,
        norm_interval=zero.clone() if norm_interval is None else norm_interval,
        cosine=zero.clone() if cosine is None else cosine,
        lambda_direction=zero.clone(),
        lambda_interval=zero.clone(),
        total_dot_direction=zero.clone(),
        total_dot_interval=zero.clone(),
        conflict=conflict,
        opposed=opposed,
        nonfinite=nonfinite,
        coefficients_feasible=coefficients_feasible,
        update_skipped=update_skipped,
        compensation_applied=compensation_applied,
        compensation_infeasible=compensation_infeasible,
        fallback_to_original=fallback_to_original,
        strategy=strategy,
        raw_lambda_direction=raw_lambda_direction,
        raw_lambda_interval=raw_lambda_interval,
        coefficient_clipped=coefficient_clipped,
        coefficients_finite=coefficients_finite,
        lb_feasibility_applicable=lb_feasibility_applicable,
        lb_interval_feasible=lb_interval_feasible,
        gate_triggered=gate_triggered,
        gate_changed_output=gate_changed_output,
        pg_feasible=pg_feasible,
        pg_status=pg_status,
    )


def _applied_statistics(
    *,
    dot: torch.Tensor,
    norm_direction: torch.Tensor,
    norm_interval: torch.Tensor,
    cosine: torch.Tensor,
    lambda_direction: torch.Tensor,
    lambda_interval: torch.Tensor,
    strategy: str,
    raw_lambda_direction: torch.Tensor | None = None,
    raw_lambda_interval: torch.Tensor | None = None,
    coefficient_clipped: bool = False,
    coefficients_finite: bool = True,
    lb_feasibility_applicable: bool = True,
    lb_interval_feasible: bool | None = True,
    gate_triggered: bool = False,
    gate_changed_output: bool = False,
    pg_feasible: bool | None = None,
    pg_status: str = "",
) -> GradientStatistics:
    zero = dot.new_zeros(())
    return GradientStatistics(
        dot=dot,
        norm_direction=norm_direction,
        norm_interval=norm_interval,
        cosine=cosine,
        lambda_direction=lambda_direction,
        lambda_interval=lambda_interval,
        total_dot_direction=zero.clone(),
        total_dot_interval=zero.clone(),
        conflict=True,
        opposed=False,
        nonfinite=False,
        coefficients_feasible=coefficients_finite and (
            lb_interval_feasible is not False if lb_feasibility_applicable else False
        ),
        update_skipped=False,
        compensation_applied=True,
        compensation_infeasible=False,
        fallback_to_original=False,
        strategy=strategy,
        raw_lambda_direction=raw_lambda_direction,
        raw_lambda_interval=raw_lambda_interval,
        coefficient_clipped=coefficient_clipped,
        coefficients_finite=coefficients_finite,
        lb_feasibility_applicable=lb_feasibility_applicable,
        lb_interval_feasible=lb_interval_feasible,
        gate_triggered=gate_triggered,
        gate_changed_output=gate_changed_output,
        pg_feasible=pg_feasible,
        pg_status=pg_status,
    )


def _raw_bgc_coefficients(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    *,
    delta_d: float,
    delta_i: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        (-c / b) * (1.0 + delta_d),
        (-c / a) * (1.0 + delta_i),
    )


def _solve_progress_guard_qp(
    a: float,
    b: float,
    c: float,
    *,
    kappa: float,
    delta_d: float,
    delta_i: float,
) -> ProgressGuardResult:
    """Solve the 2-D convex QP in normalized coordinates.

    Returns a structured result so that mathematical infeasibility is not
    conflated with invalid input or numerical failure.
    """
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return ProgressGuardResult(None, None, "invalid_input")
    if a <= 0.0 or b <= 0.0 or c >= 0.0:
        return ProgressGuardResult(None, None, "invalid_input")

    lambda_d0 = -c / b
    lambda_i0 = -c / a
    if not (math.isfinite(lambda_d0) and math.isfinite(lambda_i0)):
        return ProgressGuardResult(None, None, "numerical_failure")
    if lambda_d0 < 0.0 or lambda_i0 < 0.0:
        return ProgressGuardResult(None, None, "invalid_input")
    if lambda_d0 == 0.0 or lambda_i0 == 0.0:
        return ProgressGuardResult(None, None, "numerical_failure")

    # Stable Qmax: avoid a*b and c*c intermediate overflow.
    sqrt_a = math.sqrt(a)
    sqrt_b = math.sqrt(b)
    if not (math.isfinite(sqrt_a) and math.isfinite(sqrt_b)):
        return ProgressGuardResult(None, None, "numerical_failure")
    cosine = (c / sqrt_a) / sqrt_b
    if not math.isfinite(cosine):
        return ProgressGuardResult(None, None, "numerical_failure")
    if cosine == 0.0:
        return ProgressGuardResult(None, None, "numerical_failure")
    if cosine >= 0.0:
        return ProgressGuardResult(None, None, "invalid_input")
    cosine_sq = cosine * cosine
    if cosine_sq == 0.0:
        return ProgressGuardResult(None, None, "numerical_failure")
    qmax = 1.0 / cosine_sq
    if not math.isfinite(qmax):
        return ProgressGuardResult(None, None, "numerical_failure")
    if qmax < 1.0:
        return ProgressGuardResult(None, None, "invalid_input")

    qd_raw = 1.0 + delta_d
    qi_raw = 1.0 + delta_i

    # All constraints are written as a*qD + b*qI <= rhs.
    constraints: list[tuple[float, float, float]] = [
        (-1.0, 0.0, -1.0),
        (1.0, 0.0, qmax),
        (0.0, -1.0, -1.0),
        (0.0, 1.0, qmax),
        (lambda_i0 * lambda_d0, -lambda_i0, 1.0 - kappa - lambda_i0),
        (-lambda_d0, lambda_d0 * lambda_i0, 1.0 - kappa - lambda_d0),
    ]
    if any(not all(math.isfinite(v) for v in row) for row in constraints):
        return ProgressGuardResult(None, None, "numerical_failure")

    tol = 1e-9
    saw_nonfinite_candidate = False

    def feasible(qd: float, qi: float) -> bool:
        return all(a_q * qd + b_q * qi <= rhs + tol for a_q, b_q, rhs in constraints)

    candidates: list[tuple[float, float]] = []

    def add_candidate(qd: float, qi: float) -> None:
        nonlocal saw_nonfinite_candidate
        if not (math.isfinite(qd) and math.isfinite(qi)):
            saw_nonfinite_candidate = True
            return
        if feasible(qd, qi):
            candidates.append((qd, qi))

    add_candidate(qd_raw, qi_raw)

    for a_q, b_q, rhs in constraints:
        denom = a_q * a_q + b_q * b_q
        if denom <= 1e-30:
            continue
        offset = (a_q * qd_raw + b_q * qi_raw - rhs) / denom
        add_candidate(qd_raw - offset * a_q, qi_raw - offset * b_q)

    for i, (a1, b1, r1) in enumerate(constraints):
        for a2, b2, r2 in constraints[i + 1 :]:
            det = a1 * b2 - a2 * b1
            if abs(det) <= 1e-30:
                continue
            add_candidate(
                (r1 * b2 - b1 * r2) / det,
                (a1 * r2 - r1 * a2) / det,
            )

    if not candidates:
        if saw_nonfinite_candidate:
            return ProgressGuardResult(None, None, "numerical_failure")
        return ProgressGuardResult(None, None, "infeasible")

    best: tuple[float, float] | None = None
    best_key: tuple[float, float, float] | None = None
    for qd, qi in candidates:
        if not (math.isfinite(qd) and math.isfinite(qi)):
            saw_nonfinite_candidate = True
            continue
        score = (qd - qd_raw) ** 2 + (qi - qi_raw) ** 2
        if not math.isfinite(score):
            saw_nonfinite_candidate = True
            continue
        key = (score, qd, qi)
        if best_key is None or key < best_key:
            best_key = key
            best = (qd, qi)

    if best is None:
        return ProgressGuardResult(None, None, "numerical_failure")
    return ProgressGuardResult(best[0], best[1], "feasible")


def _progress_guard_coefficients(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    *,
    delta_d: float,
    delta_i: float,
    progress_floor: float,
) -> tuple[float, float] | None:
    """Pick (lambda_D, lambda_I) so that both objectives keep at least
    `progress_floor` of their squared-gradient first-order progress.

    Interior points are taken `delta_d` / `delta_i` of the feasible-interval
    **width** away from each bound, so narrow intervals (near-opposed gradients)
    stay usable instead of collapsing to an empty set.

    For `d_total = (1+lambda_I) g_D + (1+lambda_D) g_I`:
        P_D = a + c + lambda_I a + lambda_D c
        P_I = b + c + lambda_I c + lambda_D b
    Search over the interior of the feasible rectangle (including the
    P_D == P_I intersections) and return the pair with the largest normalized
    min(P_D/a, P_I/b) that still satisfies both floors. Returns None when no
    feasible pair exists, in which case the caller falls back to g_D + g_I.
    """
    a_f, b_f, c_f = float(a), float(b), float(c)
    if not (a_f > 0.0 and b_f > 0.0):
        return None

    lower_d, upper_d = -c_f / b_f, a_f / (-c_f)
    lower_i, upper_i = -c_f / a_f, b_f / (-c_f)
    span_d, span_i = upper_d - lower_d, upper_i - lower_i
    d_lo, d_hi = lower_d + delta_d * span_d, upper_d - delta_d * span_d
    i_lo, i_hi = lower_i + delta_i * span_i, upper_i - delta_i * span_i
    if not (0.0 < d_lo < d_hi and 0.0 < i_lo < i_hi):
        return None

    base_d = a_f + c_f
    base_i = b_f + c_f

    def progress(lambda_direction: float, lambda_interval: float) -> tuple[float, float]:
        return (
            base_d + lambda_interval * a_f + lambda_direction * c_f,
            base_i + lambda_interval * c_f + lambda_direction * b_f,
        )

    candidates = [(d_lo, i_lo), (d_lo, i_hi), (d_hi, i_lo), (d_hi, i_hi)]
    if abs(b_f - c_f) > 1e-300:
        for lambda_interval in (i_lo, i_hi):
            lambda_direction = ((a_f - c_f) * lambda_interval - (b_f - a_f)) / (b_f - c_f)
            if d_lo < lambda_direction < d_hi:
                candidates.append((lambda_direction, lambda_interval))
    if abs(a_f - c_f) > 1e-300:
        for lambda_direction in (d_lo, d_hi):
            lambda_interval = ((b_f - a_f) + (b_f - c_f) * lambda_direction) / (a_f - c_f)
            if i_lo < lambda_interval < i_hi:
                candidates.append((lambda_direction, lambda_interval))

    best: tuple[float, float] | None = None
    best_score = -math.inf
    for lambda_direction, lambda_interval in candidates:
        progress_direction, progress_interval = progress(lambda_direction, lambda_interval)
        if progress_direction < progress_floor * a_f or progress_interval < progress_floor * b_f:
            continue
        score = min(progress_direction / a_f, progress_interval / b_f)
        if score > best_score:
            best_score = score
            best = (lambda_direction, lambda_interval)
    return best


def compute_gradient_statistics(
    grad_direction: Sequence[torch.Tensor | None],
    grad_interval: Sequence[torch.Tensor | None],
    *,
    strategy: CompensationStrategy = "lower_bound",
    delta_d: float = 0.1,
    delta_i: float = 0.1,
    eps: float = 1e-12,
    conflict_tol: float = 1e-8,
    collinear_tol: float = 1e-6,
    max_abs_cosine: float | None = None,
    progress_floor: float = 0.5,
) -> GradientStatistics:
    """Compute scalar BGC quantities without materializing flattened copies.

    Accumulation is performed in float64 so logging dot products and norms do
    not overflow merely because a finite gradient is large in float32.

    `max_abs_cosine` is an optional ablation gate: when set, compensation is
    only applied if |cos(g_D, g_I)| is below it. Near-opposed gradients admit a
    very narrow feasible interval, where the lower-bound rule keeps both
    objectives decreasing only by almost discarding the progress on the
    dominant objective, so such steps fall back to the original g_D + g_I.
    """

    if strategy not in (
        "midpoint",
        "lower_bound",
        "progress_guard",
        "unprotected",
        "lb_clip",
        "progress_guard_qp_020",
        "progress_guard_qp_050",
        "gate_070",
    ):
        raise ValueError(f"Unknown compensation strategy: {strategy!r}")
    if strategy in NEW_STRATEGIES and delta_d != delta_i:
        raise ValueError(
            f"strategy {strategy!r} requires delta_d == delta_i; "
            f"got delta_d={delta_d!r}, delta_i={delta_i!r}."
        )
    if strategy in NEW_STRATEGIES and max_abs_cosine is not None:
        raise ValueError(
            f"strategy {strategy!r} does not support legacy max_abs_cosine; "
            "use the gate_070 strategy or a legacy strategy explicitly."
        )
    if strategy != "midpoint" and (delta_d <= 0.0 or delta_i <= 0.0):
        raise ValueError(
            "delta_d and delta_i must be positive for lower_bound, progress_guard, "
            "unprotected, lb_clip, progress_guard_qp_*, and gate_070."
        )
    if strategy == "progress_guard" and not (delta_d < 0.5 and delta_i < 0.5):
        raise ValueError("delta_d and delta_i must be < 0.5 for the progress_guard interior fraction.")
    if not (0.0 < progress_floor <= 1.0):
        raise ValueError(f"progress_floor must be in (0, 1], got {progress_floor!r}")
    if max_abs_cosine is not None and not (0.0 < max_abs_cosine <= 1.0):
        raise ValueError(f"max_abs_cosine must be in (0, 1] or None, got {max_abs_cosine!r}")

    reference = _reference_tensor(grad_direction, grad_interval)
    if _has_nonfinite_gradient(grad_direction, grad_interval):
        return _zero_statistics(
            reference,
            strategy=strategy,
            conflict=False,
            opposed=False,
            nonfinite=True,
            coefficients_feasible=False,
            update_skipped=True,
        )

    zero = _zero_scalar(reference)
    a = zero.clone()
    b = zero.clone()
    c = zero.clone()

    for direction, interval in _iter_gradient_pairs(grad_direction, grad_interval):
        if direction is None and interval is None:
            continue
        direction64 = direction.to(torch.float64) if direction is not None else torch.zeros_like(interval, dtype=torch.float64)
        interval64 = interval.to(torch.float64) if interval is not None else torch.zeros_like(direction, dtype=torch.float64)
        a = a + direction64.square().sum()
        b = b + interval64.square().sum()
        c = c + (direction64 * interval64).sum()

    norm_direction = a.sqrt()
    norm_interval = b.sqrt()
    if not bool(
        torch.isfinite(a)
        and torch.isfinite(b)
        and torch.isfinite(c)
        and torch.isfinite(norm_direction)
        and torch.isfinite(norm_interval)
    ):
        return _zero_statistics(
            reference,
            strategy=strategy,
            conflict=False,
            opposed=False,
            nonfinite=True,
            coefficients_feasible=False,
            update_skipped=True,
        )
    if norm_direction == 0.0 or norm_interval == 0.0:
        return _zero_statistics(
            reference,
            strategy=strategy,
            conflict=False,
            opposed=False,
            nonfinite=False,
            coefficients_feasible=True,
            update_skipped=False,
            dot=c,
            norm_direction=norm_direction,
            norm_interval=norm_interval,
        )
    gradient_product = norm_direction * norm_interval
    if bool(torch.isfinite(gradient_product)) and gradient_product <= eps:
        return _zero_statistics(
            reference,
            strategy=strategy,
            conflict=False,
            opposed=False,
            nonfinite=False,
            coefficients_feasible=True,
            update_skipped=False,
            dot=c,
            norm_direction=norm_direction,
            norm_interval=norm_interval,
        )
    cosine = ((c / norm_direction) / norm_interval).clamp(min=-1.0, max=1.0)

    conflict = bool(cosine < -conflict_tol)
    if not conflict:
        gate_triggered = strategy == "gate_070" and bool(cosine.abs() >= 0.7)
        return _zero_statistics(
            reference,
            strategy=strategy,
            conflict=False,
            opposed=False,
            nonfinite=False,
            coefficients_feasible=True,
            update_skipped=False,
            dot=c,
            norm_direction=norm_direction,
            norm_interval=norm_interval,
            cosine=cosine,
            gate_triggered=gate_triggered,
            gate_changed_output=False,
        )

    if strategy == "gate_070" and bool(cosine.abs() >= 0.7):
        raw_lambda_direction, raw_lambda_interval = _raw_bgc_coefficients(
            a, b, c, delta_d=delta_d, delta_i=delta_i
        )
        return _zero_statistics(
            reference,
            strategy=strategy,
            conflict=True,
            opposed=False,
            nonfinite=False,
            coefficients_feasible=False,
            update_skipped=False,
            compensation_infeasible=False,
            fallback_to_original=True,
            dot=c,
            norm_direction=norm_direction,
            norm_interval=norm_interval,
            cosine=cosine,
            raw_lambda_direction=raw_lambda_direction,
            raw_lambda_interval=raw_lambda_interval,
            coefficients_finite=bool(
                torch.isfinite(raw_lambda_direction) and torch.isfinite(raw_lambda_interval)
            ),
            lb_feasibility_applicable=False,
            lb_interval_feasible=None,
            gate_triggered=True,
            gate_changed_output=False,
        )

    if max_abs_cosine is not None and cosine.abs() >= max_abs_cosine:
        return _zero_statistics(
            reference,
            strategy=strategy,
            conflict=True,
            opposed=False,
            nonfinite=False,
            coefficients_feasible=False,
            update_skipped=False,
            compensation_infeasible=False,
            fallback_to_original=True,
            dot=c,
            norm_direction=norm_direction,
            norm_interval=norm_interval,
            cosine=cosine,
        )

    opposed = bool(cosine.abs() >= 1.0 - collinear_tol)
    if opposed:
        return _zero_statistics(
            reference,
            strategy=strategy,
            conflict=True,
            opposed=True,
            nonfinite=False,
            coefficients_feasible=False,
            update_skipped=False,
            compensation_infeasible=True,
            fallback_to_original=True,
            dot=c,
            norm_direction=norm_direction,
            norm_interval=norm_interval,
            cosine=cosine,
        )

    lower_direction = -c / b
    upper_direction = a / (-c)
    lower_interval = -c / a
    upper_interval = b / (-c)

    raw_lambda_direction, raw_lambda_interval = _raw_bgc_coefficients(
        a,
        b,
        c,
        delta_d=delta_d,
        delta_i=delta_i,
    )

    coefficient_clipped = False
    coefficients_finite = True
    lb_feasibility_applicable = True
    lb_interval_feasible: bool | None = True
    pg_feasible: bool | None = None
    pg_status = ""

    if strategy == "midpoint":
        lambda_direction = 0.5 * (lower_direction + upper_direction)
        lambda_interval = 0.5 * (lower_interval + upper_interval)
    elif strategy == "progress_guard":
        selected = _progress_guard_coefficients(
            a, b, c, delta_d=delta_d, delta_i=delta_i, progress_floor=progress_floor,
        )
        if selected is None:
            return _zero_statistics(
                reference,
                strategy=strategy,
                conflict=True,
                opposed=False,
                nonfinite=False,
                coefficients_feasible=False,
                update_skipped=False,
                compensation_infeasible=True,
                fallback_to_original=True,
                dot=c,
                norm_direction=norm_direction,
                norm_interval=norm_interval,
                cosine=cosine,
            )
        lambda_direction = a.new_tensor(selected[0])
        lambda_interval = a.new_tensor(selected[1])
    elif strategy == "lower_bound":
        lambda_direction = raw_lambda_direction
        lambda_interval = raw_lambda_interval
    elif strategy == "unprotected":
        lambda_direction = raw_lambda_direction
        lambda_interval = raw_lambda_interval
        coefficients_finite = bool(
            torch.isfinite(raw_lambda_direction) and torch.isfinite(raw_lambda_interval)
        )
        lb_feasibility_applicable = False
        lb_interval_feasible = None
    elif strategy == "gate_070":
        lambda_direction = raw_lambda_direction
        lambda_interval = raw_lambda_interval
        coefficients_finite = bool(
            torch.isfinite(raw_lambda_direction) and torch.isfinite(raw_lambda_interval)
        )
        lb_feasibility_applicable = False
        lb_interval_feasible = None
    elif strategy == "lb_clip":
        lambda_direction = torch.clamp(raw_lambda_direction, min=lower_direction, max=upper_direction)
        lambda_interval = torch.clamp(raw_lambda_interval, min=lower_interval, max=upper_interval)
        coefficient_clipped = bool(
            lambda_direction != raw_lambda_direction or lambda_interval != raw_lambda_interval
        )
    elif strategy in ("progress_guard_qp_020", "progress_guard_qp_050"):
        kappa = 0.2 if strategy == "progress_guard_qp_020" else 0.5
        solution = _solve_progress_guard_qp(
            float(a),
            float(b),
            float(c),
            kappa=kappa,
            delta_d=delta_d,
            delta_i=delta_i,
        )
        if solution.status != "feasible":
            return _zero_statistics(
                reference,
                strategy=strategy,
                conflict=True,
                opposed=False,
                nonfinite=False,
                coefficients_feasible=False,
                update_skipped=False,
                compensation_infeasible=(solution.status == "infeasible"),
                fallback_to_original=True,
                dot=c,
                norm_direction=norm_direction,
                norm_interval=norm_interval,
                cosine=cosine,
                raw_lambda_direction=raw_lambda_direction,
                raw_lambda_interval=raw_lambda_interval,
                coefficients_finite=bool(
                    torch.isfinite(raw_lambda_direction)
                    and torch.isfinite(raw_lambda_interval)
                ),
                lb_feasibility_applicable=True,
                lb_interval_feasible=False,
                pg_feasible=(False if solution.status == "infeasible" else None),
                pg_status=solution.status,
            )
        assert solution.q_direction is not None and solution.q_interval is not None
        q_d, q_i = solution.q_direction, solution.q_interval
        lambda_direction = lower_direction * q_d
        lambda_interval = lower_interval * q_i
        pg_feasible = True
        pg_status = "feasible"
    else:
        raise ValueError(f"Unknown compensation strategy: {strategy!r}")

    finite_lambdas = bool(torch.isfinite(lambda_direction) and torch.isfinite(lambda_interval))
    if not finite_lambdas:
        return _zero_statistics(
            reference,
            strategy=strategy,
            conflict=True,
            opposed=False,
            nonfinite=False,
            coefficients_feasible=False,
            update_skipped=False,
            compensation_infeasible=False,
            fallback_to_original=True,
            dot=c,
            norm_direction=norm_direction,
            norm_interval=norm_interval,
            cosine=cosine,
            raw_lambda_direction=raw_lambda_direction,
            raw_lambda_interval=raw_lambda_interval,
            coefficients_finite=False,
            lb_feasibility_applicable=False,
            lb_interval_feasible=None,
            pg_feasible=pg_feasible,
            pg_status=pg_status,
        )

    if strategy in ("midpoint", "lower_bound", "progress_guard"):
        feasible = bool(
            lower_direction < lambda_direction < upper_direction
            and lower_interval < lambda_interval < upper_interval
        )
        if not feasible:
            return _zero_statistics(
                reference,
                strategy=strategy,
                conflict=True,
                opposed=False,
                nonfinite=False,
                coefficients_feasible=False,
                update_skipped=False,
                compensation_infeasible=True,
                fallback_to_original=True,
                dot=c,
                norm_direction=norm_direction,
                norm_interval=norm_interval,
                cosine=cosine,
                raw_lambda_direction=raw_lambda_direction,
                raw_lambda_interval=raw_lambda_interval,
                pg_feasible=pg_feasible,
                pg_status=pg_status,
            )

    return _applied_statistics(
        dot=c,
        norm_direction=norm_direction,
        norm_interval=norm_interval,
        cosine=cosine,
        lambda_direction=lambda_direction,
        lambda_interval=lambda_interval,
        strategy=strategy,
        raw_lambda_direction=raw_lambda_direction,
        raw_lambda_interval=raw_lambda_interval,
        coefficient_clipped=coefficient_clipped,
        coefficients_finite=coefficients_finite,
        lb_feasibility_applicable=lb_feasibility_applicable,
        lb_interval_feasible=lb_interval_feasible,
        pg_feasible=pg_feasible,
        pg_status=pg_status,
    )


def _combine_pair(
    direction: torch.Tensor | None,
    interval: torch.Tensor | None,
    *,
    mode: CompensationMode,
    lambda_direction: torch.Tensor,
    lambda_interval: torch.Tensor,
    nonfinite: bool,
    compensation_applied: bool,
    fallback_to_original: bool,
) -> torch.Tensor | None:
    if direction is None and interval is None:
        return None
    if direction is None:
        direction = torch.zeros_like(interval)
    if interval is None:
        interval = torch.zeros_like(direction)
    if nonfinite:
        return torch.zeros_like(direction)

    if mode == "direction":
        return direction
    if mode == "interval":
        return interval
    if mode == "joint":
        return direction + interval
    if mode == "bgc":
        if fallback_to_original or not compensation_applied:
            return direction + interval
        direction_update = direction + lambda_direction.to(direction.dtype) * interval
        interval_update = interval + lambda_interval.to(interval.dtype) * direction
        return direction_update + interval_update
    raise ValueError(f"Unknown compensation mode: {mode!r}")


def combine_gradients(
    grad_direction: Sequence[torch.Tensor | None],
    grad_interval: Sequence[torch.Tensor | None],
    *,
    mode: CompensationMode = "bgc",
    strategy: CompensationStrategy = "lower_bound",
    delta_d: float = 0.1,
    delta_i: float = 0.1,
    eps: float = 1e-12,
    conflict_tol: float = 1e-8,
    collinear_tol: float = 1e-6,
    max_abs_cosine: float | None = None,
    progress_floor: float = 0.5,
) -> tuple[list[torch.Tensor | None], GradientStatistics]:
    """Construct one update direction from two shared-parameter gradients."""

    if strategy in NEW_STRATEGIES and mode != "bgc":
        raise ValueError(
            f"strategy {strategy!r} requires mode='bgc'; got mode={mode!r}."
        )

    stats = compute_gradient_statistics(
        grad_direction,
        grad_interval,
        strategy=strategy,
        delta_d=delta_d,
        delta_i=delta_i,
        eps=eps,
        conflict_tol=conflict_tol,
        collinear_tol=collinear_tol,
        max_abs_cosine=max_abs_cosine,
        progress_floor=progress_floor,
    )
    combined = [
        _combine_pair(
            direction,
            interval,
            mode=mode,
            lambda_direction=stats.lambda_direction,
            lambda_interval=stats.lambda_interval,
            nonfinite=stats.nonfinite,
            compensation_applied=stats.compensation_applied,
            fallback_to_original=stats.fallback_to_original,
        )
        for direction, interval in _iter_gradient_pairs(grad_direction, grad_interval)
    ]

    if stats.gate_triggered and stats.conflict and stats.raw_lambda_direction is not None:
        unprotected = [
            _combine_pair(
                direction,
                interval,
                mode=mode,
                lambda_direction=stats.raw_lambda_direction,
                lambda_interval=stats.raw_lambda_interval,
                nonfinite=False,
                compensation_applied=True,
                fallback_to_original=False,
            )
            for direction, interval in _iter_gradient_pairs(grad_direction, grad_interval)
        ]
        changed = False
        for gated, raw in zip(combined, unprotected):
            if gated is None or raw is None:
                changed = changed or (gated is not raw)
                continue
            if not torch.allclose(
                gated,
                raw,
                rtol=GATE_OUTPUT_RTOL,
                atol=GATE_OUTPUT_ATOL,
            ):
                changed = True
                break
        stats.gate_changed_output = changed

    if any(total is not None and not bool(torch.isfinite(total).all()) for total in combined):
        combined = [None if total is None else torch.zeros_like(total) for total in combined]
        stats.nonfinite = True
        stats.update_skipped = True
        stats.coefficients_feasible = False
        stats.coefficients_finite = False
        stats.lb_feasibility_applicable = False
        stats.lb_interval_feasible = None
        stats.compensation_applied = False
        stats.compensation_infeasible = False
        stats.fallback_to_original = False
        stats.gate_changed_output = False
        if stats.strategy in ("progress_guard_qp_020", "progress_guard_qp_050"):
            stats.pg_feasible = None
            stats.pg_status = "numerical_failure"
        stats.lambda_direction = stats.lambda_direction.new_zeros(())
        stats.lambda_interval = stats.lambda_interval.new_zeros(())

    total_dot_direction = stats.dot.new_zeros(())
    total_dot_interval = stats.dot.new_zeros(())
    for direction, interval, total in zip(grad_direction, grad_interval, combined):
        if total is None:
            continue
        total64 = total.to(torch.float64)
        if direction is not None:
            total_dot_direction = total_dot_direction + (direction.to(torch.float64) * total64).sum()
        if interval is not None:
            total_dot_interval = total_dot_interval + (interval.to(torch.float64) * total64).sum()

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


def alphaflow_objective_values(
    prediction: torch.Tensor,
    velocity: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute the two decomposed objectives and their weighted total."""
    if prediction.shape != velocity.shape or prediction.shape != target.shape:
        raise ValueError(
            "prediction, velocity, and target must have identical shapes, got "
            f"{prediction.shape}, {velocity.shape}, and {target.shape}."
        )
    direction = weight * (prediction - velocity).square().flatten(1).mean(1)
    interval = weight * (2.0 * (velocity - target) * prediction).flatten(1).mean(1)
    total = weight * (prediction - target).square().flatten(1).mean(1)
    return {
        "direction": direction.mean(),
        "interval": interval.mean(),
        "total": total.mean(),
    }


def objective_step_change_metrics(
    before: Mapping[str, torch.Tensor],
    after: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Compare objective values on the same data and detached targets."""
    direction_delta = after["direction"] - before["direction"]
    interval_delta = after["interval"] - before["interval"]
    total_delta = after["total"] - before["total"]
    directional_decreased = direction_delta < 0
    interval_decreased = interval_delta < 0
    return {
        "direction_delta": direction_delta,
        "interval_delta": interval_delta,
        "total_delta": total_delta,
        "direction_decreased": directional_decreased.to(direction_delta.dtype),
        "interval_decreased": interval_decreased.to(direction_delta.dtype),
        "both_decreased": (directional_decreased & interval_decreased).to(direction_delta.dtype),
    }


class GradientCompensationMonitor:
    """Track cumulative conflict and compensation outcome rates."""

    def __init__(self):
        self.total_steps = 0
        self.conflict_steps = 0
        self.applied_steps = 0
        self.infeasible_steps = 0
        self.fallback_steps = 0
        self.nonfinite_steps = 0
        self.skipped_steps = 0
        self.coefficient_clipped_steps = 0
        self.gate_triggered_steps = 0
        self.gate_changed_steps = 0
        self.pg_infeasible_steps = 0
        self.pg_invalid_input_steps = 0
        self.pg_numerical_failure_steps = 0

    def update(self, stats: GradientStatistics) -> dict[str, torch.Tensor]:
        self.total_steps += 1
        self.conflict_steps += int(stats.conflict)
        self.applied_steps += int(stats.compensation_applied)
        self.infeasible_steps += int(stats.compensation_infeasible)
        self.fallback_steps += int(stats.fallback_to_original)
        self.nonfinite_steps += int(stats.nonfinite)
        self.skipped_steps += int(stats.update_skipped)
        self.coefficient_clipped_steps += int(stats.coefficient_clipped)
        self.gate_triggered_steps += int(stats.gate_triggered)
        self.gate_changed_steps += int(stats.gate_changed_output)
        self.pg_infeasible_steps += int(stats.pg_feasible is False)
        self.pg_invalid_input_steps += int(stats.pg_status == "invalid_input")
        self.pg_numerical_failure_steps += int(stats.pg_status == "numerical_failure")
        device = stats.dot.device
        conflict_denominator = max(self.conflict_steps, 1)
        return {
            "conflict_rate": torch.as_tensor(self.conflict_steps / self.total_steps, device=device),
            "compensation_trigger_rate": torch.as_tensor(self.applied_steps / self.total_steps, device=device),
            "compensation_success_rate": torch.as_tensor(self.applied_steps / conflict_denominator, device=device),
            "compensation_infeasible_rate": torch.as_tensor(self.infeasible_steps / self.total_steps, device=device),
            "fallback_rate": torch.as_tensor(self.fallback_steps / self.total_steps, device=device),
            "nonfinite_rate": torch.as_tensor(self.nonfinite_steps / self.total_steps, device=device),
            "update_skipped_rate": torch.as_tensor(self.skipped_steps / self.total_steps, device=device),
            "coefficient_clipped_rate": torch.as_tensor(self.coefficient_clipped_steps / self.total_steps, device=device),
            "gate_trigger_rate": torch.as_tensor(self.gate_triggered_steps / self.total_steps, device=device),
            "gate_changed_output_rate": torch.as_tensor(self.gate_changed_steps / self.total_steps, device=device),
            "pg_infeasible_rate": torch.as_tensor(self.pg_infeasible_steps / self.total_steps, device=device),
            "pg_invalid_input_rate": torch.as_tensor(self.pg_invalid_input_steps / self.total_steps, device=device),
            "pg_numerical_failure_rate": torch.as_tensor(self.pg_numerical_failure_steps / self.total_steps, device=device),
        }


class AdamUpdateMonitor:
    """Track whether Adam's actual parameter update descends both objectives."""

    def __init__(self):
        self.monitored_updates = 0
        self.both_negative_updates = 0

    def update(self, projections: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        gd_projection = projections["gd_dot_delta_theta"]
        gi_projection = projections["gi_dot_delta_theta"]
        both_negative = bool((gd_projection < 0) & (gi_projection < 0))
        self.monitored_updates += 1
        self.both_negative_updates += int(both_negative)
        device = gd_projection.device
        return {
            "both_negative": torch.as_tensor(float(both_negative), device=device),
            "both_negative_rate": torch.as_tensor(
                self.both_negative_updates / self.monitored_updates, device=device
            ),
            "monitored_updates": torch.as_tensor(float(self.monitored_updates), device=device),
        }


class GradientCompensationAccumulator:
    """Accumulate raw g_D/g_I over microbatches, then combine them once."""

    def __init__(self, parameters: Sequence[torch.nn.Parameter]):
        self.parameters = [parameter for parameter in parameters if parameter.requires_grad]
        if not self.parameters:
            raise ValueError("GradientCompensationAccumulator requires trainable parameters.")
        self.grad_direction: list[torch.Tensor | None] = [None] * len(self.parameters)
        self.grad_interval: list[torch.Tensor | None] = [None] * len(self.parameters)
        self._gradient_scale = 1.0
        self._amp_scale: float | None = None
        self._loss_scale: float | None = None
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
        if scale <= 0.0:
            raise ValueError(f"scale must be positive, got {scale}.")

        amp_scale = float(grad_scaler.get_scale()) if grad_scaler is not None else 1.0
        if self._amp_scale is None:
            self._amp_scale = amp_scale
        elif not math.isclose(self._amp_scale, amp_scale, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("AMP scale changed between microbatches; finalize before changing it.")
        if self._loss_scale is None:
            self._loss_scale = float(scale)
        elif not math.isclose(self._loss_scale, float(scale), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("Loss scale changed between microbatches; use one scale per logical batch.")
        self._gradient_scale = self._amp_scale * self._loss_scale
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
        strategy: CompensationStrategy = "lower_bound",
        delta_d: float = 0.1,
        delta_i: float = 0.1,
        eps: float = 1e-12,
        conflict_tol: float = 1e-8,
        collinear_tol: float = 1e-6,
        max_abs_cosine: float | None = None,
        progress_floor: float = 0.5,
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
            strategy=strategy,
            delta_d=delta_d,
            delta_i=delta_i,
            eps=eps,
            conflict_tol=conflict_tol,
            collinear_tol=collinear_tol,
            max_abs_cosine=max_abs_cosine,
            progress_floor=progress_floor,
        )
        stats = _unscale_statistics(stats, self._gradient_scale**2)

        should_skip = stats.nonfinite
        if not should_skip:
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
        parameter_update_sq = None
        parameter_update_max_abs = None
        for parameter, before, direction_grad, interval_grad in zip(
            self.parameters,
            parameter_snapshot,
            self.grad_direction,
            self.grad_interval,
        ):
            delta = parameter.detach() - before
            delta64 = delta.to(torch.float64)
            update_value = delta64.square().sum()
            max_abs_value = delta64.abs().max()
            parameter_update_sq = update_value if parameter_update_sq is None else parameter_update_sq + update_value
            parameter_update_max_abs = max_abs_value if parameter_update_max_abs is None else torch.maximum(parameter_update_max_abs, max_abs_value)
            if direction_grad is not None:
                value = (direction_grad.detach().to(torch.float64) * delta.to(torch.float64)).sum()
                direction_projection = value if direction_projection is None else direction_projection + value
            if interval_grad is not None:
                value = (interval_grad.detach().to(torch.float64) * delta.to(torch.float64)).sum()
                interval_projection = value if interval_projection is None else interval_projection + value
        zero = torch.zeros((), device=self.parameters[0].device, dtype=torch.float64)
        scale_squared = self._gradient_scale**2
        return {
            "gd_dot_delta_theta": (direction_projection / scale_squared) if direction_projection is not None else zero,
            "gi_dot_delta_theta": (interval_projection / scale_squared) if interval_projection is not None else zero,
            "parameter_update_norm": parameter_update_sq.sqrt() if parameter_update_sq is not None else zero,
            "parameter_update_max_abs": parameter_update_max_abs if parameter_update_max_abs is not None else zero,
        }
