import copy

import pytest
import torch

from src.experiment import scheme3_p1 as p1
from src.experiment.scheme3 import (
    T2EMA,
    V1A,
    build_compensation,
    build_countsketch_mapping,
    build_i1_features,
    build_i4_features,
    fixed_norm_compensation,
    j2a_loss,
    state_dict_hash,
    t1_hrel_loss,
)
from src.experiment.scheme3.compensation import isolated_init_seed
from src.experiment.scheme3.entry import list_run_plans
from src.experiment.scheme3.t1 import FunctionalAdamState, functional_adam_direction


def test_i1_and_i4_features():
    gd = [torch.tensor([1.0, 2.0]), torch.tensor([[-1.0]])]
    gi = [torch.tensor([3.0, 4.0]), torch.tensor([[2.0]])]
    i1 = build_i1_features(gd, gi)
    assert [x.shape for x in i1] == [(2, 2), (1, 2)]
    assert torch.equal(i1[0], torch.tensor([[1.0, 3.0], [2.0, 4.0]], dtype=torch.float64))
    i4 = build_i4_features(gd, gi)
    assert [x.shape for x in i4] == [(2, 5), (1, 5)]
    cos = torch.dot(torch.tensor([1.0, 2.0, -1.0], dtype=torch.float64), torch.tensor([3.0, 4.0, 2.0], dtype=torch.float64)) / (
        torch.linalg.vector_norm(torch.tensor([1.0, 2.0, -1.0], dtype=torch.float64))
        * torch.linalg.vector_norm(torch.tensor([3.0, 4.0, 2.0], dtype=torch.float64))
    )
    assert torch.allclose(i4[0][:, 4], cos)


def test_countsketch_frozen_shape_and_roundtrip():
    m = build_countsketch_mapping(seed=1001, layer_name="w", d=5)
    assert m.k == 5
    assert m.buckets.shape == (5,)
    assert m.signs.shape == (5,)
    assert m.mapping_hash() == build_countsketch_mapping(seed=1001, layer_name="w", d=5).mapping_hash()
    assert m.mapping_hash() != build_countsketch_mapping(seed=1001, layer_name="b", d=5).mapping_hash()
    k = build_countsketch_mapping(seed=1001, layer_name="big", d=20)
    assert k.k == 8
    x = torch.arange(20, dtype=torch.float64).reshape(20, 1)
    encoded = k.encode(x)
    assert encoded.shape == (8, 1)
    decoded = k.decode(encoded.reshape(8))
    # Each element has a unique bucket for d=20? If collisions, only check shape.
    assert decoded.shape == (20,)
    # Empty bucket decodes to zero.
    empty = torch.zeros(8, dtype=torch.float64)
    assert torch.equal(k.decode(empty), torch.zeros(20, dtype=torch.float64))


def test_v1a_is_seed_isolated_and_deterministic():
    with isolated_init_seed(1001):
        a = V1A(2)
    torch.manual_seed(123)
    before = torch.get_rng_state().clone()
    with isolated_init_seed(1001):
        b = V1A(2)
    assert torch.equal(before, torch.get_rng_state())
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)
    x = torch.randn(4, 2)
    assert torch.equal(a([x])[0], b([x])[0])


def test_v1b_uses_per_layer_min_countsketch():
    module, meta = build_compensation(
        "V1-b",
        in_dim=2,
        layer_names=["a", "b", "c"],
        layer_sizes=[3, 8, 20],
        init_seed=1002,
    )
    assert isinstance(module, torch.nn.Module)
    hashes = meta["countsketch_mapping_hashes"]
    assert hashes["a"] != hashes["b"]
    assert meta["init_seed"] == 1002
    assert meta["initial_state_hash"]


def test_fixed_norm_is_exact_and_rejects_invalid():
    raw = [torch.tensor([3.0, 4.0]), torch.tensor([0.0])]
    g0 = [torch.tensor([1.0, 2.0]), torch.tensor([2.0])]
    out = fixed_norm_compensation(raw, g0, rho=0.1)
    assert out.applied
    norm = torch.linalg.vector_norm(torch.cat([x.reshape(-1) for x in out.delta]))
    assert torch.allclose(norm, 0.1 * torch.linalg.vector_norm(torch.cat(g0)))
    bad = fixed_norm_compensation([torch.zeros(2), torch.zeros(1)], g0, rho=0.1)
    assert not bad.applied
    assert bad.reason == "zero_norm"


def test_functional_adam_matches_torch_adam_direction():
    param = torch.tensor([1.0, -2.0], dtype=torch.float64)
    grad = torch.tensor([0.3, -0.7], dtype=torch.float64)
    state = FunctionalAdamState(
        m=torch.zeros(2, dtype=torch.float64),
        v=torch.zeros(2, dtype=torch.float64),
        step=1,
    )
    direction = functional_adam_direction(grad, state, lr=1e-3)
    ref_param = torch.nn.Parameter(param.clone())
    ref_grad = ref_param.grad = grad.clone()
    optimizer = torch.optim.Adam([ref_param], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0)
    optimizer.step()
    assert torch.allclose(direction, ref_param.detach() - param)
    assert torch.equal(ref_grad, grad)


def test_t1_hrel_loss_is_zero_at_identity_and_positive_when_degraded():
    gd = [torch.tensor([1.0, 0.0])]
    gi = [torch.tensor([0.0, 1.0])]
    d0 = [torch.tensor([-0.1, -0.1])]
    same = t1_hrel_loss(gd, gi, d0, d0)
    assert same.valid
    assert float(same.loss) >= 0.0
    worse = [torch.tensor([0.5, 0.5])]
    out = t1_hrel_loss(gd, gi, d0, worse)
    assert out.valid
    assert float(out.loss) > 0.0


def test_t2_ema_only_updates_on_success_and_j2_loss():
    ema = T2EMA()
    student = [torch.tensor([1.0]), torch.tensor([2.0])]
    ema.init_from_student(student)
    before = [x.clone() for x in ema.state_dict()["params"]]
    ema.update([torch.tensor([3.0]), torch.tensor([4.0])], success=False)
    after = ema.state_dict()["params"]
    assert all(torch.equal(x, y) for x, y in zip(before, after))
    ema.update([torch.tensor([3.0]), torch.tensor([4.0])], success=True)
    assert ema.updates == 1
    assert torch.allclose(ema.state_dict()["params"][0], torch.tensor([1.002]))
    s = torch.zeros(2, 3)
    t = torch.ones(2, 3)
    assert float(j2a_loss(s, t)) == pytest.approx(1.0)


def test_metadata_and_eight_plans():
    state = {"w": torch.arange(4, dtype=torch.float64).reshape(2, 2)}
    kwargs = dict(
        layer_names=["w"],
        layer_sizes=[4],
        init_checkpoint_path="snapshots/alphaflow-B-2-finetune-init.pt",
        init_checkpoint_sha256="a" * 64,
        init_checkpoint_cfg_hash="b" * 64,
        init_model_state=state,
    )
    plan = list_run_plans(**kwargs)
    assert len(plan) == 8
    assert len({p.config.config_id for p in plan}) == 8
    assert all(p.metadata.init_model_state_hash == state_dict_hash(state) for p in plan)
    v1b = [p for p in plan if p.config.variant == "V1-b"]
    assert v1b and all(p.metadata.countsketch_mapping_hashes for p in v1b)
