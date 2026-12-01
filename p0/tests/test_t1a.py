import torch

from p0 import t1a


def _v(vals):
    return torch.tensor(vals, dtype=torch.float64)


def test_relative_losses_vanish_at_zero_change():
    g = _v([1.0, 2.0, -1.0])
    du = torch.zeros(3, dtype=torch.float64)
    assert float(t1a.rel_f1(g, du, kappa=0.1).item()) == 0.0
    assert float(t1a.rel_f3(g, du, kappa=0.1).item()) == 0.0
    # gradients are finite (no 0/0)
    du2 = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    loss = t1a.rel_f1(g, du2, kappa=0.1) + t1a.rel_f3(g, du2, kappa=0.1)
    loss.backward()
    assert torch.isfinite(du2.grad).all()


def test_f1_f3_feasible_sets_agree_for_kappa_zero():
    torch.manual_seed(0)
    g = _v([1.0, -2.0, 0.5])
    dots = torch.tensor([0.3, -0.3, 0.0, 1e-3, -1e-3], dtype=torch.float64)
    for d in dots:
        direction = _v([1.0, 0.0, 0.0])
        du = direction * torch.sign(d)
        f1_pen = float(t1a.rel_f1(g, du, 0.0).item()) > 0
        f3_pen = float(t1a.rel_f3(g, du, 0.0).item()) > 0
        # both penalize exactly when the projected dot is negative
        expected = float(torch.dot(g, du)) < -1e-12
        if abs(float(torch.dot(g, du))) > 1e-12:
            assert f1_pen == expected
            assert f3_pen == expected


def test_relative_weight_decay_cancels_in_difference():
    torch.manual_seed(1)
    g = torch.randn(5, dtype=torch.float64)
    theta = torch.randn(5, dtype=torch.float64)
    u0 = torch.randn(5, dtype=torch.float64)
    u1 = torch.randn(5, dtype=torch.float64)
    eta, lam = 0.1, 0.03
    d0 = t1a.actual_step(u0, theta, eta, lam)
    d1 = t1a.actual_step(u1, theta, eta, lam)
    diff = t1a.progress(g, d1) - t1a.progress(g, d0)
    expected = eta * torch.dot(g, u1 - u0)
    assert torch.allclose(diff, expected, atol=1e-12)


def test_align_requires_positive_alignment():
    g = _v([1.0, 0.0])
    aligned = _v([2.0, 0.0])
    anti = _v([-2.0, 0.0])
    assert float(t1a.align_loss(g, aligned, 0.5).item()) == 0.0
    assert float(t1a.align_loss(g, anti, 0.5).item()) > 0.0
    assert float(t1a.align_loss(g, torch.zeros(2, dtype=torch.float64), 0.5).item()) == 0.0
    # orthogonal step passes only when kappa == 0
    orth = _v([0.0, 1.0])
    assert float(t1a.align_loss(g, orth, 0.0).item()) == 0.0
    assert float(t1a.align_loss(g, orth, 0.1).item()) > 0.0


def test_fixed_absolute_margin_is_dimensionally_consistent():
    g = _v([2.0, 0.0])
    s_ref = 0.5
    d_aligned = _v([3.0, 0.0])  # g^T d = 6
    c = 0.1
    assert float(t1a.fixed_loss(g, d_aligned, c, s_ref).item()) == 0.0
    d_weak = _v([0.1, 0.0])  # g^T d = 0.2 < 0.1*2*0.5 = 0.1? no: 0.1 threshold
    assert float(t1a.fixed_loss(g, d_weak, c, s_ref).item()) == 0.0
    d_bad = _v([-1.0, 0.0])
    assert float(t1a.fixed_loss(g, d_bad, c, s_ref).item()) > 0.0


def test_tilde_norm_zero_at_origin():
    z = torch.zeros(4, dtype=torch.float64)
    assert float(t1a._tilde_norm(z, 1e-12).item()) == 0.0
    z2 = _v([1e-20, 0.0, 0.0, 0.0])
    assert float(t1a._tilde_norm(z2, 1e-12).item()) >= 0.0
