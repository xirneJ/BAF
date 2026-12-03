import copy

import pytest
import torch

from src.experiment.rng_protocol import (
    RNG_PROTOCOL_VERSION,
    RNGProtocolError,
    RNG_STREAMS,
    IndependentRNGProtocol,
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
