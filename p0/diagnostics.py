"""P0 offline information-retention diagnostics (approved P0-B4).

No training, no GPU, no optimizer/parameter mutation.  Provides encoders /
decoders for random compression and CountSketch, plus the v1.8.1 diagnostics:

- orthogonal projection: energy retention,
- general compression: reconstruction error,
- encoded/decoded cosine errors and norm-ratio error,
- explicit masks / valid fractions (v1.8.1 section 5.3).

The reconstruction error intentionally does NOT require encoded or decoded
vectors to be non-zero: if ``D(E(x)) == 0`` and ``x != 0`` the error is 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence
import math

import torch

from p0.numerics import stable_norm


class LinearEncoder:
    """Linear encoder with a matching pseudoinverse decoder."""

    def __init__(self, matrix: torch.Tensor, name: str = "linear"):
        self.matrix = torch.as_tensor(matrix, dtype=torch.float64)
        if self.matrix.ndim != 2:
            raise ValueError("matrix must be [d_out, d_in]")
        self.name = name
        self._pinv: Optional[torch.Tensor] = None

    @property
    def d_in(self) -> int:
        return int(self.matrix.shape[1])

    @property
    def d_out(self) -> int:
        return int(self.matrix.shape[0])

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.matrix @ torch.as_tensor(x, dtype=torch.float64).reshape(-1)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if self._pinv is None:
            self._pinv = torch.linalg.pinv(self.matrix)
        return self._pinv @ torch.as_tensor(z, dtype=torch.float64).reshape(-1)

    @classmethod
    def gaussian(cls, d_in: int, d_out: int, *, seed: int = 0, orthogonalize: bool = False) -> "LinearEncoder":
        gen = torch.Generator().manual_seed(int(seed))
        matrix = torch.randn(d_out, d_in, generator=gen, dtype=torch.float64)
        if orthogonalize:
            # orthonormal rows via QR of the transposed matrix
            q, _ = torch.linalg.qr(matrix.T)
            matrix = q[:, :d_out].T
        return cls(matrix, name="gaussian")

    @classmethod
    def countsketch(cls, d_in: int, d_out: int, *, seed: int = 0) -> "CountSketchEncoder":
        return CountSketchEncoder(d_in, d_out, seed=seed)


class CountSketchEncoder:
    """CountSketch encoder with the standard transpose/count decoder."""

    def __init__(self, d_in: int, d_out: int, *, seed: int = 0):
        if d_out <= 0 or d_in <= 0:
            raise ValueError("d_in and d_out must be positive")
        gen = torch.Generator().manual_seed(int(seed))
        self._d_in = int(d_in)
        self._d_out = int(d_out)
        self._buckets = torch.randint(0, self._d_out, (self._d_in,), generator=gen)
        signs = torch.randint(0, 2, (self._d_in,), generator=gen, dtype=torch.int64) * 2 - 1
        self._signs = signs.to(torch.float64)

    @property
    def d_in(self) -> int:
        return self._d_in

    @property
    def d_out(self) -> int:
        return self._d_out

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
        if x.numel() != self._d_in:
            raise ValueError("input dimension mismatch")
        z = torch.zeros(self._d_out, dtype=torch.float64)
        z.index_add_(0, self._buckets, self._signs * x)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = torch.as_tensor(z, dtype=torch.float64).reshape(-1)
        counts = torch.bincount(self._buckets, minlength=self._d_out).to(torch.float64)
        inv = torch.where(counts > 0, 1.0 / counts, torch.zeros_like(counts))
        return self._signs * z[self._buckets] * inv[self._buckets]


@dataclass
class DiagnosticResult:
    reconstruction_error: Optional[float]
    encoded_cosine_error: Optional[float]
    decoded_cosine_error: Optional[float]
    norm_ratio_error: Optional[float]
    valid_fraction_recon: float
    valid_fraction_enc_cos: float
    valid_fraction_dec_cos: float
    valid_fraction_norm: float


def _finite_norm(x: torch.Tensor) -> float:
    x = torch.as_tensor(x, dtype=torch.float64)
    if not bool(torch.isfinite(x).all()):
        return float("nan")
    value, _ = stable_norm(x)
    return float(value.item())


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = torch.as_tensor(a, dtype=torch.float64)
    b = torch.as_tensor(b, dtype=torch.float64)
    na, _ = stable_norm(a)
    nb, _ = stable_norm(b)
    if bool(na == 0) or bool(nb == 0):
        raise ValueError("cosine is undefined for a zero vector")
    return float(torch.clamp(torch.dot(a, b) / (na * nb), -1.0, 1.0).item())


def pair_diagnostics(
    x: torch.Tensor,
    y: torch.Tensor,
    encoder: LinearEncoder,
    *,
    eps_x_abs: float = 1e-12,
    eps_enc_abs: float = 1e-12,
) -> DiagnosticResult:
    """v1.8.1 §5.3 diagnostics for one vector pair.

    Reconstruction uses only ``mask_recon`` (original x valid, finite, non-zero);
    encoded/decoded cosine and norm-ratio use their own non-zero masks.
    """
    x = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
    y = torch.as_tensor(y, dtype=torch.float64).reshape(-1)
    ex = encoder.encode(x)
    ey = encoder.encode(y)
    dx = encoder.decode(ex)
    dy = encoder.decode(ey)

    nx = _finite_norm(x)
    ny = _finite_norm(y)
    nex = _finite_norm(ex)
    ney = _finite_norm(ey)
    ndx = _finite_norm(dx)
    ndy = _finite_norm(dy)

    mask_recon = bool(math.isfinite(nx) and nx > eps_x_abs)
    mask_enc = bool(
        math.isfinite(nex)
        and math.isfinite(ney)
        and nex > eps_enc_abs
        and ney > eps_enc_abs
    )
    mask_dec = bool(
        math.isfinite(ndx)
        and math.isfinite(ndy)
        and ndx > eps_enc_abs
        and ndy > eps_enc_abs
    )
    mask_norm = bool(mask_enc)

    recon = None
    if mask_recon:
        diff_norm, _ = stable_norm(x - dx)
        recon = float((diff_norm.item() ** 2) / (nx ** 2))

    enc_cos_err = None
    if mask_enc:
        enc_cos_err = abs(_cos(ex, ey) - _cos(x, y))

    dec_cos_err = None
    if mask_dec:
        dec_cos_err = abs(_cos(dx, dy) - _cos(x, y))

    norm_err = None
    if mask_norm:
        norm_err = abs((nex / ney) - (nx / ny))

    return DiagnosticResult(
        reconstruction_error=recon,
        encoded_cosine_error=enc_cos_err,
        decoded_cosine_error=dec_cos_err,
        norm_ratio_error=norm_err,
        valid_fraction_recon=1.0 if mask_recon else 0.0,
        valid_fraction_enc_cos=1.0 if mask_enc else 0.0,
        valid_fraction_dec_cos=1.0 if mask_dec else 0.0,
        valid_fraction_norm=1.0 if mask_norm else 0.0,
    )


def orthogonal_energy_retention(projection: torch.Tensor, x: torch.Tensor) -> float:
    """Energy retention for an orthogonal projection matrix ``P``.

    Valid only when ``P^T P == P`` and ``P^2 == P``; general random compression
    must use :func:`pair_diagnostics` instead.
    """
    p = torch.as_tensor(projection, dtype=torch.float64)
    if p.ndim != 2 or p.shape[0] != p.shape[1]:
        raise ValueError("projection must be a square matrix")
    if not torch.allclose(p.T @ p, p, atol=1e-8, rtol=1e-8):
        raise ValueError("projection is not orthogonal; use reconstruction diagnostics")
    if not torch.allclose(p @ p, p, atol=1e-8, rtol=1e-8):
        raise ValueError("projection is not idempotent")
    x = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
    nx, _ = stable_norm(x)
    if bool(nx == 0):
        raise ValueError("energy retention undefined for zero vector")
    px, _ = stable_norm(p @ x)
    return float((px / nx).item() ** 2)


def mask_trigger_rates(masks: Dict[str, Sequence[bool]]) -> Dict[str, float]:
    """Return per-mask true fraction; useful for v1.8.1 valid-fraction logging."""
    out: Dict[str, float] = {}
    for name, values in masks.items():
        vals = [bool(v) for v in values]
        out[name] = float(sum(vals) / len(vals)) if vals else 0.0
    return out


def summarize_svd_classification(
    gD: torch.Tensor,
    gI: torch.Tensor,
    *,
    eps_g_abs: float = 1e-12,
    tau_rank: float = 1e-8,
    tau_floor: float = 10.0 * torch.finfo(torch.float64).eps,
) -> Dict[str, Any]:
    """Thin wrapper around the frozen scaled-SVD classifier (diagnostic only)."""
    from p0.numerics import svd_classify

    return svd_classify(
        gD,
        gI,
        eps_g_abs=eps_g_abs,
        tau_rank=tau_rank,
        tau_floor=tau_floor,
    )
