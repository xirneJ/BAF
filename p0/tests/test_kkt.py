import torch

from p0 import kkt


def _vec(vals):
    return torch.tensor(vals, dtype=torch.float64)


def test_independent_both_active():
    gD = _vec([1.0, 0.0])
    gI = _vec([0.0, 1.0])
    g0 = _vec([1.0, 1.0])
    res = kkt.solve_hard_constraints(gD, gI, g0, 3.0, 3.0)
    assert res["status"] == "certified"
    assert res["branch"] == "well_conditioned"
    assert torch.allclose(res["u"], _vec([2.0, 2.0]), atol=1e-10)


def test_u_zero_feasible_is_unique_min_norm():
    gD = _vec([1.0, 0.0])
    gI = _vec([0.0, 1.0])
    g0 = _vec([1.0, 1.0])
    res = kkt.solve_hard_constraints(gD, gI, g0, 1.0, 1.0)
    assert res["status"] == "certified"
    assert torch.allclose(res["u"], torch.zeros(2, dtype=torch.float64), atol=1e-12)

    cert = kkt.kkt_certificate(
        torch.zeros(2, dtype=torch.float64), gD, gI, g0, 1.0, 1.0
    )
    assert cert["status"] == "certified"
    assert cert["reason"] == "u_zero_feasible"
    assert cert["lambdas"] == (0.0, 0.0)


def test_single_active_constraint():
    gD = _vec([1.0, 0.0])
    gI = _vec([0.0, 1.0])
    g0 = _vec([1.0, 1.0])
    res = kkt.solve_hard_constraints(gD, gI, g0, 3.0, -10.0)
    assert res["status"] == "certified"
    assert torch.allclose(res["u"], _vec([2.0, 0.0]), atol=1e-10)


def test_exact_same_direction_collinear():
    gD = _vec([1.0, 0.0])
    gI = _vec([2.0, 0.0])
    g0 = _vec([3.0, 0.0])
    res = kkt.solve_hard_constraints(gD, gI, g0, 4.0, 6.0, exact_collinear=True)
    assert res["status"] == "certified"
    assert res["branch"] == "exact_collinear"
    assert torch.allclose(res["u"], _vec([1.0, 0.0]), atol=1e-10)


def test_exact_opposite_direction_infeasible():
    gD = _vec([1.0, 0.0])
    gI = _vec([-1.0, 0.0])
    g0 = _vec([0.0, 0.0])
    res = kkt.solve_hard_constraints(gD, gI, g0, 1.0, 1.0, exact_collinear=True)
    assert res["infeasible_math"] is True
    assert res["status"] == "infeasible_math"


def test_exact_opposite_direction_feasible():
    gD = _vec([1.0, 0.0])
    gI = _vec([-1.0, 0.0])
    g0 = _vec([0.0, 0.0])
    res = kkt.solve_hard_constraints(gD, gI, g0, 0.0, 0.0, exact_collinear=True)
    assert res["status"] == "certified"
    assert torch.allclose(res["u"], _vec([0.0, 0.0]), atol=1e-12)


def test_zero_gradient_cases():
    # gD = 0, gI != 0: feasible iff mD <= 0
    gD = _vec([0.0, 0.0])
    gI = _vec([1.0, 0.0])
    g0 = _vec([1.0, 0.0])
    res = kkt.solve_hard_constraints(gD, gI, g0, -1.0, 2.0)
    assert res["status"] == "certified"
    assert res["branch"] == "zero_gradient"
    assert torch.allclose(res["u"], _vec([1.0, 0.0]), atol=1e-10)

    res_bad = kkt.solve_hard_constraints(gD, gI, g0, 1.0, 2.0)
    assert res_bad["infeasible_math"] is True

    # gI = 0, gD != 0: symmetric
    res2 = kkt.solve_hard_constraints(gI, gD, g0, 2.0, -1.0)
    assert res2["status"] == "certified"


def test_near_rank_flags_and_status():
    gD = _vec([1.0, 0.0])
    gI = _vec([1.0, 1e-6])
    res = kkt.solve_hard_constraints(
        gD, gI, _vec([1.0, 0.0]), 2.0, 2.0, tau_rank=1e-6
    )
    assert res["branch"] == "near_rank_deficient"
    assert res["flags"]["ratio_near_rank_deficient"] is True
    assert res["flags"]["absolute_near_rank_deficient"] is False
    if res["u"] is not None:
        feas = kkt._feasibility(
            res["u"], gD, gI, _vec([1.0, 0.0]), 2.0, 2.0
        )
        assert feas["feasible"] is True


def test_precision_floor_flag_reported_independently():
    gD = _vec([1e4, 0.0])
    gI = _vec([1e4, 2.5e-12])
    res = kkt.solve_hard_constraints(gD, gI, _vec([1e4, 0.0]), 2e4, 2e4)
    assert res["flags"]["precision_floor_flag"] is True
    assert res["flags"]["rank_deficient_below_precision_floor"] is True
    assert res["flags"]["absolute_near_rank_deficient"] is False


def test_debug_gram_inconsistency_downgrades_certificate():
    gD = _vec([1.0, 0.0])
    gI = _vec([0.0, 1.0])
    g0 = _vec([1.0, 1.0])
    res = kkt.solve_hard_constraints(
        gD, gI, g0, 3.0, 3.0, debug_gram_inconsistent=True
    )
    assert res["status"] == "not_confirmed"
    assert res["certified"] is False


def test_multiplier_non_unique_still_certified():
    gD = _vec([1.0, 0.0])
    gI = _vec([2.0, 0.0])
    g0 = _vec([3.0, 0.0])
    cert = kkt.kkt_certificate(
        _vec([1.0, 0.0]), gD, gI, g0, 4.0, 6.0
    )
    assert cert["status"] == "certified"
    assert cert["active_set"] == ("D",)


def test_bound_states():
    assert (
        kkt.classify_bound_state(
            infeasible_math=True, certified=False, norm_u_hard=None, B=1.0
        )
        == "infeasible_math"
    )
    assert (
        kkt.classify_bound_state(
            infeasible_math=False, certified=True, norm_u_hard=0.5, B=1.0
        )
        == "feasible_math_ok"
    )
    assert (
        kkt.classify_bound_state(
            infeasible_math=False, certified=True, norm_u_hard=2.0, B=1.0
        )
        == "bound_constrained_infeasible"
    )
    assert (
        kkt.classify_bound_state(
            infeasible_math=False,
            certified=False,
            norm_u_hard=None,
            B=1.0,
            bound_feasible_candidate_norm=0.8,
        )
        == "bound_feasible_uncertified"
    )
    assert (
        kkt.classify_bound_state(
            infeasible_math=False, certified=False, norm_u_hard=None, B=1.0
        )
        == "bound_unknown"
    )


def test_clipping_must_reverify_original_constraints():
    gD = _vec([1.0, 0.0])
    gI = _vec([0.0, 1.0])
    g0 = _vec([1.0, 1.0])
    out = kkt.clip_and_verify(
        _vec([2.0, 2.0]), gD, gI, g0, 3.0, 3.0, B=1.5
    )
    assert out["clipped"] is True
    assert out["feasible"] is False
    assert out["status"] == "clipped_infeasible"

    ok = kkt.clip_and_verify(
        _vec([0.5, 0.5]), gD, gI, g0, 1.0, 1.0, B=1.0
    )
    assert ok["clipped"] is False
    assert ok["feasible"] is True
