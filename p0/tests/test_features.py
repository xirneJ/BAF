import copy

import torch

from p0.features import (
    BASE_FEATURE_NAMES,
    V1MLP,
    build_v1_features,
    feature_slices,
)


def _make_layers(sizes):
    torch.manual_seed(0)
    layers = []
    for n in sizes:
        layers.append(
            {
                "gD": torch.randn(n, dtype=torch.float64),
                "gI": torch.randn(n, dtype=torch.float64),
                "m": torch.randn(n, dtype=torch.float64) * 1e-3,
                "v": torch.rand(n, dtype=torch.float64) * 1e-6,
                "theta": torch.randn(n, dtype=torch.float64) * 0.1,
            }
        )
    return layers


def _globals():
    return {
        "progress": 0.1,
        "ema_normD": 0.5,
        "ema_normI": 0.7,
        "ema_norm0": 0.9,
        "ema_cos": 0.2,
        "ratio_norm": 0.01,
        "ema_comp_ratio": 0.05,
        "ema_cos_gu": 0.3,
        "ema_norm_u_ratio": 0.8,
    }


def test_feature_dimensions_24_plus_2k():
    layers = _make_layers([60, 40])
    K = 8
    projections = [(0.01 * k, -0.02 * k) for k in range(K)]
    out = build_v1_features(layers, _globals(), projections=projections)
    assert out["d_in"] == 24 + 2 * K
    assert out["features"].shape == (100, 24 + 2 * K)
    assert len(out["names"]) == 24 + 2 * K
    assert out["names"][:24] == BASE_FEATURE_NAMES
    assert not torch.isnan(out["features"]).any()
    slices = feature_slices(layers)
    assert sum(s.stop - s.start for s in slices) == 100


def test_feature_builder_without_projections_is_24():
    layers = _make_layers([10])
    out = build_v1_features(layers, _globals())
    assert out["d_in"] == 24
    assert out["features"].shape == (10, 24)


def test_chunked_mlp_forward_matches_full():
    torch.manual_seed(1)
    d_in = 24 + 16
    x = torch.randn(103, d_in, dtype=torch.float64)
    mlp = V1MLP(d_in, hidden=8).double()
    full = mlp(x)
    chunked = mlp.forward_chunked(x, chunk_size=7)
    assert torch.allclose(full, chunked, atol=1e-14)


def test_chunked_mlp_gradients_match_full():
    torch.manual_seed(2)
    d_in = 24 + 16
    x = torch.randn(103, d_in, dtype=torch.float64)
    mlp_full = V1MLP(d_in, hidden=8).double()
    mlp_chunk = copy.deepcopy(mlp_full)

    loss_full = mlp_full(x).sum()
    loss_full.backward()
    loss_chunk = mlp_chunk.forward_chunked(x, chunk_size=7).sum()
    loss_chunk.backward()

    for p_full, p_chunk in zip(mlp_full.parameters(), mlp_chunk.parameters()):
        assert torch.allclose(p_full.grad, p_chunk.grad, atol=1e-13)
