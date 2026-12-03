import copy

import pytest

from src.experiment.budget import (
    BUDGET_VERSION,
    BudgetError,
    BudgetState,
    BudgetTracker,
    UpdateStatus,
    classify_update_status,
    validate_budget_relations,
)


def test_success_skip_partial_unknown_never_mix_budget_units():
    tracker = BudgetTracker()
    a0 = tracker.begin_attempt()
    tracker.record_attempt(a0, UpdateStatus.SUCCESS, ema_updated=True, optimizer_step=True)
    a1 = tracker.begin_attempt()
    tracker.record_attempt(a1, UpdateStatus.SKIP)
    a2 = tracker.begin_attempt()
    tracker.record_attempt(a2, UpdateStatus.PARTIAL, optimizer_step=True)
    a3 = tracker.begin_attempt()
    tracker.record_attempt(a3, UpdateStatus.UNKNOWN)

    assert tracker.state.attempts == 4
    assert tracker.state.successful_updates == 1
    assert tracker.state.skipped_updates == 1
    assert tracker.state.partial_updates == 1
    assert tracker.state.unknown_updates == 1
    assert tracker.state.ema_updates == 1
    assert tracker.state.optimizer_steps == 2  # success + partial, but not budget
    assert tracker.can_continue(2)
    assert not tracker.can_continue(1)


def test_attempt_ids_are_unique_and_cannot_be_double_counted():
    tracker = BudgetTracker()
    attempt = tracker.begin_attempt()
    tracker.record_attempt(attempt, "success")
    with pytest.raises(BudgetError):
        tracker.record_attempt(attempt, "success")
    assert tracker.state.successful_updates == 1


def test_checkpoint_roundtrip_continues_counts():
    tracker = BudgetTracker()
    for _ in range(3):
        attempt = tracker.begin_attempt()
        tracker.record_attempt(attempt, "success")
    payload = copy.deepcopy(tracker.state_dict())

    restored = BudgetTracker()
    restored.load_state_dict(payload)
    assert restored.state.successful_updates == 3
    assert restored.state.attempts == 3
    assert restored.begin_attempt() == 3
    assert restored.state.version == BUDGET_VERSION


def test_budget_relation_validation():
    validate_budget_relations(100, 1000, 5000, 4000)
    with pytest.raises(BudgetError):
        validate_budget_relations(1000, 100, 5000, 4900)
    with pytest.raises(BudgetError):
        validate_budget_relations(100, 1000, 5000, 5000)
    with pytest.raises(BudgetError):
        BudgetState.from_dict({"version": "wrong"})


def test_update_status_classification_from_real_execution_signals():
    class _BGCStats:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    assert classify_update_status(optimizer_stepped=True) == UpdateStatus.SUCCESS
    assert classify_update_status(optimizer_stepped=False) == UpdateStatus.SKIP
    assert classify_update_status(
        optimizer_stepped=False, gradients_finite=False
    ) == UpdateStatus.SKIP
    assert classify_update_status(
        optimizer_stepped=True, bgc_stats=_BGCStats(nonfinite=True)
    ) == UpdateStatus.UNKNOWN
    assert classify_update_status(
        optimizer_stepped=True, bgc_stats=_BGCStats(update_skipped=True)
    ) == UpdateStatus.SKIP
    assert classify_update_status(
        optimizer_stepped=True, bgc_stats=_BGCStats(compensation_infeasible=True)
    ) == UpdateStatus.PARTIAL
