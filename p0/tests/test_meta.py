import torch

from p0.meta import run_meta_window, truncated_reference_grad


def _base_args():
    theta0 = torch.tensor(0.5, dtype=torch.float64)
    m0 = torch.zeros((), dtype=torch.float64)
    v0 = torch.zeros((), dtype=torch.float64)
    return theta0, m0, v0


def test_finite_difference_meta_gradient():
    theta0, m0, v0 = _base_args()
    targets = [0.1, 0.2]
    target_b = 0.3
    phi = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
    res = run_meta_window(
        theta0, m0, v0, phi, targets, target_b, lr=0.1, k_update=2, k_unroll=2
    )
    grad, = torch.autograd.grad(res["loss"], phi)
    h = 1e-6

    def loss_at(val):
        r = run_meta_window(
            theta0,
            m0,
            v0,
            torch.tensor(val, dtype=torch.float64),
            targets,
            target_b,
            lr=0.1,
            k_update=2,
            k_unroll=2,
        )
        return float(r["loss"].item())

    fd = (loss_at(0.05 + h) - loss_at(0.05 - h)) / (2 * h)
    assert abs(float(grad.item()) - fd) <= 1e-5 * max(1.0, abs(fd))


def test_window_states_equal_plain_real_trajectory():
    theta0, m0, v0 = _base_args()
    targets = [0.1, 0.2, 0.3, 0.4]
    target_b = 0.25
    phi = torch.tensor(0.07, dtype=torch.float64)
    res = run_meta_window(
        theta0, m0, v0, phi, targets, target_b, lr=0.1, k_update=4, k_unroll=2
    )
    assert res["no_grad_steps"] == 2

    # plain real trajectory, no graph at all
    theta = theta0.clone()
    m = m0.clone()
    v = v0.clone()
    from p0.meta import _step, _quadratic_grad

    with torch.no_grad():
        for t, a in enumerate(targets, start=1):
            g_new = _quadratic_grad(theta, a) + phi
            theta, m, v = _step(theta, m, v, g_new, t, lr=0.1, betas=(0.9, 0.999), eps=1e-8)
    assert torch.allclose(theta, res["theta"].detach(), atol=1e-13)
    assert torch.allclose(m, res["m"].detach(), atol=1e-13)
    assert torch.allclose(v, res["v"].detach(), atol=1e-13)
    assert torch.allclose(res["snapshots"][-1][0], theta, atol=1e-13)


def test_truncated_gradient_matches_independent_reference():
    theta0, m0, v0 = _base_args()
    targets = [0.1, 0.2, 0.3, 0.4]
    target_b = 0.25
    phi = torch.tensor(0.07, dtype=torch.float64, requires_grad=True)
    res = run_meta_window(
        theta0, m0, v0, phi, targets, target_b, lr=0.1, k_update=4, k_unroll=2
    )
    grad, = torch.autograd.grad(res["loss"], phi)
    ref_grad, ref_loss = truncated_reference_grad(
        theta0, m0, v0, phi.detach(), targets, target_b, lr=0.1, k_update=4, k_unroll=2
    )
    assert torch.allclose(res["loss"].detach(), ref_loss, atol=1e-13)
    assert torch.allclose(grad, ref_grad, atol=1e-12)


def test_k_unroll_must_not_exceed_k_update():
    theta0, m0, v0 = _base_args()
    phi = torch.tensor(0.07, dtype=torch.float64)
    try:
        run_meta_window(
            theta0, m0, v0, phi, [0.1, 0.2], 0.3, k_update=2, k_unroll=4
        )
    except ValueError:
        return
    raise AssertionError("expected ValueError for K_unroll > K_update")
