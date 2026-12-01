import pytest
import torch

from p0 import numerics


def test_min_normal_vs_min_subnormal_are_distinguished():
    assert numerics.MIN_SUBNORMAL64 > 0
    assert numerics.MIN_SUBNORMAL64 < numerics.MIN_NORMAL64
    x = torch.tensor(
        [numerics.MIN_NORMAL64, numerics.MIN_NORMAL64 / 2.0, 0.0],
        dtype=torch.float64,
    )
    flags = numerics.numeric_flags(x)
    assert flags["input_subnormal_count"] == 1
    assert flags["overflow"] is False


def test_stable_norm_matches_torch_reference():
    torch.manual_seed(0)
    x = torch.randn(1000, dtype=torch.float64) * 1e10
    v, _ = numerics.stable_norm(x)
    ref = torch.linalg.vector_norm(x)
    assert torch.allclose(v, ref, rtol=1e-14, atol=1e-12 * float(ref))


def test_stable_norm_extreme_scales_finite():
    v_big, _ = numerics.stable_norm(torch.tensor([1e300, 1e300], dtype=torch.float64))
    assert torch.isfinite(v_big)
    v_small, _ = numerics.stable_norm(
        torch.tensor([1e-300, 1e-300], dtype=torch.float64)
    )
    assert torch.isfinite(v_small)
    assert float(v_small) > 0


def test_stable_norm_overflow_is_flagged_not_silent():
    x = torch.tensor([1.5e308, 1.5e308], dtype=torch.float64)
    v, flags = numerics.stable_norm(x, check_range=True)
    assert flags["overflow"] is True
    assert not torch.isfinite(v)


def test_cos_definitions_agree_and_bounded():
    torch.manual_seed(1)
    gD = torch.randn(200, dtype=torch.float64)
    gI = torch.randn(200, dtype=torch.float64)
    out = numerics.stable_cos(gD, gI)
    assert out["defined"]
    for key in ("cos_fsum", "cos_kahan", "cos_neumaier"):
        assert abs(out[key] - out["cos"]) < 1e-12
        assert -1.0 - 1e-12 <= out[key] <= 1.0 + 1e-12
    # adjacent normal vectors: cosine is close to 1
    out2 = numerics.stable_cos(gD, gD + 1e-10 * torch.randn_like(gD))
    assert out2["cos"] > 0.999


def test_scaled_gram_units_and_separate_tolerances():
    gD = torch.tensor([1.0, 0.0], dtype=torch.float64)
    gI = torch.tensor([0.0, 1.0], dtype=torch.float64)
    gram = numerics.scaled_gram(gD, gI)
    assert abs(gram["a"] - 1.0) < 1e-12
    assert abs(gram["b"] - 1.0) < 1e-12
    assert abs(gram["c"]) < 1e-12
    assert abs(gram["det"] - 1.0) < 1e-12
    assert abs(gram["lam1"] - 1.0) < 1e-12
    assert abs(gram["s_min_gram_t"] - 1.0) < 1e-12
    # tau_lambda scales with ||g||^2 (here 1), tau_det with ||g||^4 (here 1)
    assert gram["tau_lam_t"] == pytest.approx(numerics.EPS64 * 100.0)
    assert gram["tau_det_t"] == pytest.approx(numerics.EPS64 * 100.0)


def test_svd_classify_near_zero():
    gD = torch.tensor([1e-13, 0.0], dtype=torch.float64)
    gI = torch.tensor([0.0, 1e-13], dtype=torch.float64)
    out = numerics.svd_classify(gD, gI, eps_g_abs=1e-12)
    assert out["near_zero"] is True
    assert out["classification"] == "near_zero"


def test_svd_classify_well_conditioned():
    gD = torch.tensor([1.0, 0.0], dtype=torch.float64)
    gI = torch.tensor([0.0, 1.0], dtype=torch.float64)
    out = numerics.svd_classify(gD, gI)
    assert out["classification"] == "well_conditioned"
    assert out["near_rank_deficient"] is False
    assert out["precision_floor_flag"] is False
    assert abs(out["r"] - 1.0) < 1e-12


def test_svd_classify_ratio_near_rank_but_not_absolute():
    gD = torch.tensor([1.0, 0.0], dtype=torch.float64)
    gI = torch.tensor([1.0, 1e-9], dtype=torch.float64)
    out = numerics.svd_classify(gD, gI, eps_g_abs=1e-12, tau_rank=1e-8)
    assert out["classification"] == "near_rank_deficient"
    assert out["ratio_near_rank_deficient"] is True
    assert out["absolute_near_rank_deficient"] is False
    assert out["precision_floor_flag"] is False


def test_svd_classify_precision_floor_independent_from_absolute():
    gD = torch.tensor([1e4, 0.0], dtype=torch.float64)
    gI = torch.tensor([1e4, 2.5e-12], dtype=torch.float64)
    out = numerics.svd_classify(gD, gI, eps_g_abs=1e-12, tau_rank=1e-8)
    # s_min ~ 1.8e-12 (> eps_g_abs) but s_min/s_max ~ 1.2e-16 (< tau_floor)
    assert out["absolute_near_rank_deficient"] is False
    assert out["ratio_near_rank_deficient"] is True
    assert out["precision_floor_flag"] is True
    assert out["rank_deficient_below_precision_floor"] is True
