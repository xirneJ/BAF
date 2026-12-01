"""P0 T1-A reference losses (CPU, float64).

Frozen T1-A family (v3.14 section 3.3):

- T1-A-rel compares ``u_new`` with the baseline ``u0`` through ``du = u_new - u0``.
    F1 (cosine, scale-free):
        L = [ -kappa - cos(g, du) ]_+^2,   cos = <g,du>/(||g|| * ||du||)
    F2 (dot with fixed reference scale):
        L = [ -kappa*||g||*s_ref - <g,du> ]_+^2
    F3 (homogeneous dot, same eps->0 feasible set as F1):
        L = [ -kappa*||g||*||du|| - <g,du> ]_+^2
    kappa > 0 allows a bounded *relative degradation* of the projected progress.
    Weight decay cancels in the relative difference (same theta, lambda, eta).

- T1-A-align (absolute, update-space):
        d = -dtheta = eta*(u + lambda*theta)
        L = [ kappa*||g||*||d|| - <g,d> ]_+^2
    kappa > 0 requires positive alignment of the actual step with g; it does NOT
    allow degradation. Weight decay is included in ``d``.

- T1-A-fixed (absolute, fixed reference step size):
        L = [ c*||g||*s_ref - <g,d> ]_+^2

Smoothed norms for du -> 0:
    F1 uses sqrt(||du||^2 + eps^2) in the denominator;
    F3 uses tilde||du|| = sqrt(||du||^2 + eps^2) - eps (zero at origin), so the
    smoothed constraint stays zero at du = 0 (no spurious floor).
"""

from __future__ import annotations

import torch


def _norm(x):
    return torch.linalg.vector_norm(x)


def _smooth_norm(x, eps: float):
    # sqrt(||x||^2 + eps^2): strictly positive at x=0
    return torch.sqrt(torch.sum(x * x) + eps * eps)


def _tilde_norm(x, eps: float):
    # sqrt(||x||^2 + eps^2) - eps: zero at x=0, smooth, bounded gradient
    return _smooth_norm(x, eps) - eps


def rel_f1(g, du, kappa: float, *, eps: float = 1e-12):
    ng = _norm(g)
    d = _smooth_norm(du, eps)
    cos = torch.dot(g, du) / (ng * d + eps)
    return torch.clamp(-kappa - cos, min=0.0) ** 2


def rel_f2(g, du, kappa: float, s_ref: float):
    h = -kappa * _norm(g) * s_ref - torch.dot(g, du)
    return torch.clamp(h, min=0.0) ** 2


def rel_f3(g, du, kappa: float, *, eps: float = 1e-12):
    # homogeneous dot form; eps->0 feasible set matches F1
    h = -kappa * _norm(g) * _tilde_norm(du, eps) - torch.dot(g, du)
    return torch.clamp(h, min=0.0) ** 2


def align_loss(g, d, kappa: float, *, eps: float = 1e-12):
    # use the zero-at-origin smoothed norm so d=0 gives exactly zero loss
    nd = _tilde_norm(d, eps)
    h = kappa * _norm(g) * nd - torch.dot(g, d)
    return torch.clamp(h, min=0.0) ** 2


def fixed_loss(g, d, c: float, s_ref: float):
    h = c * _norm(g) * s_ref - torch.dot(g, d)
    return torch.clamp(h, min=0.0) ** 2


def actual_step(u, theta, eta: float, weight_decay: float):
    """d = -dtheta = eta*(u + lambda*theta) (frozen definition)."""
    return -(-eta * (u + weight_decay * theta))


def progress(g, d):
    """First-order loss decrease along g for the actual step d (== g^T d)."""
    return torch.dot(g, d)
