import torch

from p0.diagnostics import (
    LinearEncoder,
    mask_trigger_rates,
    orthogonal_energy_retention,
    pair_diagnostics,
)


def test_orthogonal_projection_energy_retention():
    gen = torch.Generator().manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(6, 2, generator=gen, dtype=torch.float64))
    projection = q @ q.T
    x = torch.randn(6, generator=gen, dtype=torch.float64)
    assert 0.0 <= orthogonal_energy_retention(projection, x) <= 1.0
    in_span = q @ torch.tensor([1.0, -2.0], dtype=torch.float64)
    assert abs(orthogonal_energy_retention(projection, in_span) - 1.0) < 1e-12


def test_general_encoder_uses_reconstruction_error():
    torch.manual_seed(0)
    encoder = LinearEncoder.gaussian(8, 4, seed=1)
    x = torch.randn(8, dtype=torch.float64)
    y = torch.randn(8, dtype=torch.float64)
    result = pair_diagnostics(x, y, encoder)
    assert result.reconstruction_error is not None
    assert 0.0 <= result.reconstruction_error <= 2.0
    assert result.valid_fraction_recon == 1.0
    assert result.encoded_cosine_error is not None
    assert result.decoded_cosine_error is not None
    assert result.norm_ratio_error is not None


def test_zero_decoder_keeps_reconstruction_error_in_stats():
    class ZeroDecoderEncoder:
        def encode(self, x):
            return torch.as_tensor(x, dtype=torch.float64)

        def decode(self, z):
            return torch.zeros_like(torch.as_tensor(z, dtype=torch.float64))

    x = torch.tensor([1.0, 2.0], dtype=torch.float64)
    y = torch.tensor([2.0, 1.0], dtype=torch.float64)
    result = pair_diagnostics(x, y, ZeroDecoderEncoder())
    assert result.valid_fraction_recon == 1.0
    assert result.reconstruction_error is not None
    assert abs(result.reconstruction_error - 1.0) < 1e-12


def test_zero_encoded_vector_excluded_only_from_encoded_metrics():
    class ZeroEncoder:
        def encode(self, x):
            return torch.zeros(2, dtype=torch.float64)

        def decode(self, z):
            return torch.zeros(2, dtype=torch.float64)

    x = torch.tensor([1.0, 0.0], dtype=torch.float64)
    y = torch.tensor([0.0, 1.0], dtype=torch.float64)
    result = pair_diagnostics(x, y, ZeroEncoder())
    assert result.reconstruction_error is not None
    assert abs(result.reconstruction_error - 1.0) < 1e-12
    assert result.encoded_cosine_error is None
    assert result.decoded_cosine_error is None
    assert result.valid_fraction_enc_cos == 0.0
    assert result.valid_fraction_dec_cos == 0.0


def test_countsketch_encode_decode_shapes():
    encoder = LinearEncoder.countsketch(8, 4, seed=3)
    x = torch.randn(8, dtype=torch.float64)
    z = encoder.encode(x)
    assert z.shape == (4,)
    x_hat = encoder.decode(z)
    assert x_hat.shape == (8,)
    assert encoder.d_in == 8
    assert encoder.d_out == 4
    assert torch.isfinite(x_hat).all()


def test_projection_seed_reproducibility():
    a = LinearEncoder.gaussian(6, 3, seed=7)
    b = LinearEncoder.gaussian(6, 3, seed=7)
    c = LinearEncoder.gaussian(6, 3, seed=8)
    assert torch.equal(a.matrix, b.matrix)
    assert not torch.equal(a.matrix, c.matrix)


def test_mask_trigger_rates():
    rates = mask_trigger_rates({"a": [True, False, True, True], "b": [False, False]})
    assert abs(rates["a"] - 0.75) < 1e-12
    assert rates["b"] == 0.0


def test_extreme_scale_reconstruction_is_stable():
    class ZeroDecoderEncoder:
        def encode(self, x):
            return torch.as_tensor(x, dtype=torch.float64)

        def decode(self, z):
            return torch.zeros_like(torch.as_tensor(z, dtype=torch.float64))

    x = torch.tensor([1e150, -2e150], dtype=torch.float64)
    y = torch.tensor([2e150, 1e150], dtype=torch.float64)
    result = pair_diagnostics(x, y, ZeroDecoderEncoder())
    assert result.reconstruction_error is not None
    assert abs(result.reconstruction_error - 1.0) < 1e-12
