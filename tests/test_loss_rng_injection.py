import sys
import types

import torch

sys.modules.setdefault("wandb", types.ModuleType("wandb"))
_lpips = types.ModuleType("lpips")
_lpips.LPIPS = object
sys.modules.setdefault("lpips", _lpips)

from src.experiment.rng_protocol import (
    IndependentRNGProtocol,
    stream_choice,
    use_rng_protocol,
)
from src.structs import EasyDict
from src.training.loss import AlphaFlowLoss, sample_custom_t_steps, sample_logit_norm_time


def _cfg(**overrides):
    values = dict(
        scale=1.0,
        location=0.0,
        eps=0.0,
        timestep_distrib_type="logit_norm",
    )
    values.update(overrides)
    return EasyDict(values)


def _draw_time(protocol):
    with use_rng_protocol(protocol):
        return sample_logit_norm_time(_cfg(), (16,), device="cpu")


def test_real_time_sampler_uses_the_time_stream():
    cfg = _cfg()
    a = IndependentRNGProtocol(seed=31, attempt=2, microbatch=1)
    b = IndependentRNGProtocol(seed=31, attempt=2, microbatch=1)
    a.draw("noise", (1000,))
    assert torch.equal(_draw_time(a), _draw_time(b))

    c = IndependentRNGProtocol(seed=31, attempt=3, microbatch=1)
    assert not torch.equal(_draw_time(a), _draw_time(c))


def test_time_sampler_does_not_pollute_global_rng():
    protocol = IndependentRNGProtocol(seed=8)
    torch.manual_seed(123)
    before = torch.random.get_rng_state().clone()
    with use_rng_protocol(protocol):
        sample_logit_norm_time(_cfg(), (32,), device="cpu")
    assert torch.equal(before, torch.random.get_rng_state())


def test_custom_time_sampler_uses_time_stream_and_is_paired():
    steps = [0.0, 0.5, 1.0]
    a = IndependentRNGProtocol(seed=9, attempt=1, microbatch=2)
    b = IndependentRNGProtocol(seed=9, attempt=1, microbatch=2)
    with use_rng_protocol(a):
        first = sample_custom_t_steps(steps, (64,), device="cpu")
    with use_rng_protocol(b):
        second = sample_custom_t_steps(steps, (64,), device="cpu")
    assert torch.equal(first, second)
    assert set(first.unique().tolist()).issubset(set(steps))


def test_noise_stream_extra_consumption_does_not_change_time():
    a = IndependentRNGProtocol(seed=4, attempt=0, microbatch=0)
    b = IndependentRNGProtocol(seed=4, attempt=0, microbatch=0)
    a.draw("noise", (777,))
    assert torch.equal(_draw_time(a), _draw_time(b))


def test_adaptive_beta_and_stream_choice_are_independent_and_paired():
    cfg = EasyDict(
        timestep_distrib_type="adaptive_beta",
        init_steps=0,
        end_steps=0,
        initial_alpha=2.0,
        initial_beta=3.0,
        end_alpha=2.0,
        end_beta=3.0,
    )
    loss = AlphaFlowLoss.__new__(AlphaFlowLoss)
    a = IndependentRNGProtocol(seed=12, attempt=2, microbatch=1)
    b = IndependentRNGProtocol(seed=12, attempt=2, microbatch=1)
    with use_rng_protocol(a):
        first = loss.sample_timestep(cfg, 0, 32, torch.device("cpu"))
    with use_rng_protocol(b):
        second = loss.sample_timestep(cfg, 0, 32, torch.device("cpu"))
    assert torch.equal(first, second)
    assert torch.all((first >= 0) & (first <= 1))

    with use_rng_protocol(a):
        assert stream_choice(["x", "y", "z"], stream="augmentation") in {"x", "y", "z"}
