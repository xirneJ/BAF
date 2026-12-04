import copy

import pytest
import torch

from src.experiment.rng_protocol import (
    RNG_PROTOCOL_VERSION,
    RNGProtocolError,
    RNG_STREAMS,
    IndependentRNGProtocol,
    aggregate_rank_states,
    derive_seed,
    paired_draw,
    paired_draw_normal,
)


def _draw(protocol, stream, n=4):
    return protocol.draw(stream, (n,)).tolist()


def test_same_logical_coordinates_produce_identical_streams():
    a = IndependentRNGProtocol(seed=7, rank=0, attempt=3, microbatch=2)
    b = IndependentRNGProtocol(seed=7, rank=0, attempt=3, microbatch=2)
    for stream in RNG_STREAMS:
        assert _draw(a, stream) == _draw(b, stream)


def test_streams_attempt_rank_and_microbatch_are_separated():
    base = IndependentRNGProtocol(seed=7, rank=0, attempt=0, microbatch=0)
    assert _draw(base, "noise") != _draw(base, "class")
    assert _draw(base, "noise") != _draw(
        IndependentRNGProtocol(seed=7, rank=0, attempt=1, microbatch=0), "noise"
    )
    assert _draw(base, "noise") != _draw(
        IndependentRNGProtocol(seed=7, rank=1, attempt=0, microbatch=0), "noise"
    )
    assert _draw(base, "noise") != _draw(
        IndependentRNGProtocol(seed=7, rank=0, attempt=0, microbatch=1), "noise"
    )


def test_extra_consumption_in_one_stream_does_not_shift_another():
    a = IndependentRNGProtocol(seed=9, rank=0, attempt=4, microbatch=1)
    b = IndependentRNGProtocol(seed=9, rank=0, attempt=4, microbatch=1)
    for _ in range(1000):
        a.draw("noise", (1,))
    assert _draw(a, "class") == _draw(b, "class")
    assert _draw(a, "data") == _draw(b, "data")


def test_skip_attempt_does_not_shift_other_attempt_streams():
    a = IndependentRNGProtocol(seed=11, rank=0, attempt=0, microbatch=0)
    b = IndependentRNGProtocol(seed=11, rank=0, attempt=0, microbatch=0)
    a.advance(attempt=1, microbatch=0)  # simulated skip
    b.advance(attempt=1, microbatch=0)  # paired configuration at the same attempt
    assert _draw(a, "data") == _draw(b, "data")
    # The next logical attempt still matches a fresh protocol at that attempt.
    a.advance(attempt=2, microbatch=0)
    c = IndependentRNGProtocol(seed=11, rank=0, attempt=2, microbatch=0)
    assert _draw(a, "noise") == _draw(c, "noise")


def test_checkpoint_state_roundtrip_preserves_next_values():
    source = IndependentRNGProtocol(seed=13, rank=2, attempt=5, microbatch=3)
    source.draw("noise", (17,))
    state = copy.deepcopy(source.state_dict())
    expected = {stream: _draw(source, stream) for stream in RNG_STREAMS}

    restored = IndependentRNGProtocol(seed=13, rank=2, attempt=5, microbatch=3)
    restored.load_state_dict(state)
    assert all(_draw(restored, stream) == values for stream, values in expected.items())


def test_state_rejects_wrong_version_seed_and_rank():
    source = IndependentRNGProtocol(seed=1, rank=0)
    state = source.state_dict()
    for field, value in (("protocol_version", "bad"), ("seed", 2), ("rank", 1)):
        bad = copy.deepcopy(state)
        bad[field] = value
        target = IndependentRNGProtocol(seed=1, rank=0)
        with pytest.raises(RNGProtocolError):
            target.load_state_dict(bad)


def test_paired_draw_is_independent_of_other_stream_consumption():
    a = paired_draw(21, "noise", 3, 1, 2, (10,))
    # Consume unrelated global/stream state, then derive the same coordinate.
    for _ in range(100):
        paired_draw(21, "data", 3, 1, 2, (10,))
    b = paired_draw(21, "noise", 3, 1, 2, (10,))
    assert torch.equal(a, b)
    assert torch.equal(
        paired_draw_normal(21, "noise", 3, 1, 2, (10,)),
        paired_draw_normal(21, "noise", 3, 1, 2, (10,)),
    )
    assert derive_seed(21, "noise", 3, 1, 2) == derive_seed(21, "noise", 3, 1, 2)


def test_state_records_generator_device_and_world_size():
    state = IndependentRNGProtocol(seed=3, rank=0).state_dict()
    assert state["generator_device"] == "cpu"
    assert state["world_size"] == 1


def test_aggregate_rank_states_restores_each_rank_independently(monkeypatch):
    import src.experiment.rng_protocol as rng_protocol_module

    monkeypatch.setattr(rng_protocol_module, "_current_world_size", lambda: 2)
    p0 = IndependentRNGProtocol(seed=17, rank=0, attempt=4, microbatch=2)
    p1 = IndependentRNGProtocol(seed=17, rank=1, attempt=4, microbatch=2)
    p0.draw("noise", (11,))
    p1.draw("noise", (11,))
    state0 = p0.state_dict()
    state1 = p1.state_dict()
    expected = {
        rank: {stream: _draw(protocol, stream) for stream in RNG_STREAMS}
        for rank, protocol in ((0, p0), (1, p1))
    }
    aggregate = aggregate_rank_states([state0, state1])
    assert aggregate["world_size"] == 2
    assert set(aggregate["states_by_rank"]) == {0, 1}

    for rank, expected_streams in expected.items():
        restored = IndependentRNGProtocol(seed=17, rank=rank, attempt=4, microbatch=2)
        restored.load_state_dict(aggregate)
        assert {
            stream: _draw(restored, stream) for stream in RNG_STREAMS
        } == expected_streams


def test_aggregate_requires_complete_rank_coverage():
    state0 = IndependentRNGProtocol(seed=5, rank=0).state_dict()
    state2 = IndependentRNGProtocol(seed=5, rank=2).state_dict()
    with pytest.raises(RNGProtocolError):
        aggregate_rank_states([state0, state2])


def test_aggregate_rejects_world_size_mismatch():
    p0 = IndependentRNGProtocol(seed=23, rank=0)
    p1 = IndependentRNGProtocol(seed=23, rank=1)
    aggregate = aggregate_rank_states([p0.state_dict(), p1.state_dict()])
    target = IndependentRNGProtocol(seed=23, rank=0)
    with pytest.raises(RNGProtocolError):
        target.load_state_dict(aggregate)


def test_aggregate_does_not_substitute_rank_zero():
    p0 = IndependentRNGProtocol(seed=29, rank=0)
    aggregate = aggregate_rank_states([p0.state_dict()])
    # Force an aggregate that claims rank 1 exists but contains only rank 0.
    aggregate["world_size"] = 1
    aggregate["states_by_rank"] = {0: p0.state_dict()}
    target = IndependentRNGProtocol(seed=29, rank=1)
    with pytest.raises(RNGProtocolError):
        target.load_state_dict(aggregate)


def test_collect_rank_rng_protocol_states_without_distributed():
    from src.training.resume_policy import collect_rank_rng_protocol_states

    local = IndependentRNGProtocol(seed=31, rank=0, attempt=2, microbatch=1)
    aggregate = collect_rank_rng_protocol_states(local.state_dict())
    assert aggregate["world_size"] == 1
    assert aggregate["generator_device"] == "cpu"
    assert aggregate["states_by_rank"][0]["attempt"] == 2
    assert aggregate["states_by_rank"][0]["microbatch"] == 1
