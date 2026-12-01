import torch

from p0.projection import project_span, random_orthogonal_to_span


def _v(vals):
    return torch.tensor(vals, dtype=torch.float64)


def test_global_projection_orthogonal_axis():
    gD = _v([1.0, 0.0, 0.0])
    gI = _v([0.0, 1.0, 0.0])
    du = _v([1.0, 2.0, 3.0])
    out = project_span(gD, gI, du, mode="global")
    assert torch.allclose(out["parallel"], _v([1.0, 2.0, 0.0]), atol=1e-12)
    assert torch.allclose(out["perpendicular"], _v([0.0, 0.0, 3.0]), atol=1e-12)
    assert torch.allclose(
        out["parallel"] + out["perpendicular"], du, atol=1e-12
    )


def test_global_vs_block_are_distinct_settings():
    gD = _v([1.0, 0.0, 1.0])
    gI = _v([0.0, 1.0, 1.0])
    du = _v([1.0, 1.0, 0.0])
    gl = project_span(gD, gI, du, mode="global")
    bl = project_span(
        gD, gI, du, mode="block", block_slices=[slice(0, 2), slice(2, 3)]
    )
    assert not torch.allclose(gl["perpendicular"], bl["perpendicular"], atol=1e-8)
    # each mode is internally consistent
    assert torch.allclose(
        gl["parallel"] + gl["perpendicular"], du, atol=1e-12
    )
    assert torch.allclose(
        bl["parallel"] + bl["perpendicular"], du, atol=1e-12
    )
    assert torch.dot(gl["perpendicular"], gD) == 0.0 or abs(
        float(torch.dot(gl["perpendicular"], gD))
    ) < 1e-12


def test_rank1_fallback_flagged():
    gD = _v([1.0, 2.0, 0.0])
    gI = 2.0 * gD
    out = project_span(gD, gI, _v([1.0, 0.0, 0.0]))
    assert out["info"]["rank1"] is True
    assert abs(float(torch.dot(out["perpendicular"], gD))) < 1e-12


def test_random_orthogonal_is_orthogonal():
    gD = _v([1.0, 2.0, 3.0, 0.0])
    gI = _v([0.0, 1.0, -1.0, 2.0])
    r, info = random_orthogonal_to_span(gD, gI, seed=7)
    assert abs(float(torch.dot(r, gD))) < 1e-12
    assert abs(float(torch.dot(r, gI))) < 1e-12


def test_extreme_scale_no_nan():
    gD = _v([1e-150, 0.0])
    gI = _v([0.0, 1e-150])
    du = _v([1e-150, 2e-150])
    out = project_span(gD, gI, du)
    assert torch.isfinite(out["parallel"]).all()
    assert torch.isfinite(out["perpendicular"]).all()
    assert torch.allclose(out["parallel"], du, atol=1e-160)
