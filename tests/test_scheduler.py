import pytest

from src.experiment.config_matrix import ConfigPath, MatrixError, build_53_config_matrix
from src.experiment.scheduler import (
    BudgetPlan,
    ExperimentScheduler,
    Stage,
    select_p4_candidates,
)


def _budget():
    return BudgetPlan(n_pilot=100, n_pre=1000, n_main=5000, n_post=4000, n_confirm=1000)


def test_plan_counts_and_stage_budgets():
    scheduler = ExperimentScheduler(budget=_budget())
    plan = scheduler.plan_all()
    assert len(plan[Stage.P1]) == 5
    assert len(plan[Stage.P2]) == 16
    assert len(plan[Stage.P3]) == 32
    assert {run.budget_updates for run in plan[Stage.P1]} == {5000}
    assert {run.budget_updates for run in plan[Stage.P2]} == {5000}
    assert {run.budget_updates for run in plan[Stage.P3]} == {4000}
    assert len({run.config_id for run in plan[Stage.P1] + plan[Stage.P2] + plan[Stage.P3]}) == 53


def test_i1_i2_dependencies_are_unprotected_and_delta_matched():
    scheduler = ExperimentScheduler(budget=_budget())
    for run in scheduler.plan_stage(Stage.P3):
        dependency = scheduler.checkpoint_dependency(run.config_id)
        source = scheduler.by_id[dependency.source_config_id]
        assert source.category == ConfigPath.U
        assert source.delta == scheduler.by_id[run.config_id].delta
        assert dependency.source_budget_updates == 1000


def test_checkpoint_dependency_manifest_hash_validation():
    scheduler = ExperimentScheduler(budget=_budget())
    i1 = next(
        run
        for run in scheduler.plan_stage(Stage.P3)
        if scheduler.by_id[run.config_id].category == ConfigPath.I1
    )
    dependency = scheduler.checkpoint_dependency(
        i1.config_id,
        required_checkpoint_id="source.pt",
        required_checkpoint_sha256="a" * 64,
    )
    dependency.validate_manifest(
        {"checkpoint_id": "source.pt", "checkpoint_sha256": "a" * 64}
    )
    with pytest.raises(MatrixError):
        dependency.validate_manifest(
            {"checkpoint_id": "other.pt", "checkpoint_sha256": "a" * 64}
        )
    with pytest.raises(MatrixError):
        dependency.validate_manifest(
            {"checkpoint_id": "source.pt", "checkpoint_sha256": "b" * 64}
        )


def test_invalid_duplicate_or_incomplete_matrix_is_rejected():
    configs = build_53_config_matrix()
    with pytest.raises(MatrixError):
        ExperimentScheduler(configs[:-1], budget=_budget())
    duplicate = list(configs)
    duplicate[-1] = duplicate[0]
    with pytest.raises(MatrixError):
        ExperimentScheduler(duplicate, budget=_budget())


def test_p4_requires_explicit_shortlist_and_new_seed():
    scheduler = ExperimentScheduler(budget=_budget())
    runs = scheduler.plan_p4(["I0-d0.1-lb_clip"], seed=1)
    assert runs[0].stage == Stage.P4
    assert runs[0].seed == 1
    assert runs[0].is_unique_config is False
    with pytest.raises(MatrixError):
        select_p4_candidates({"I0-d0.1-lb_clip": 1.0})
    assert select_p4_candidates({"I0-d0.1-lb_clip": 1.0}, shortlist=["I0-d0.1-lb_clip"]) == [
        "I0-d0.1-lb_clip"
    ]


def test_p3_branch_pair_is_constructed_through_real_loader():
    scheduler = ExperimentScheduler(budget=_budget())
    calls = []

    def _loader(i1, i2, **kwargs):
        calls.append((i1.config_id, i2.config_id, kwargs))
        return object()

    pair = scheduler.construct_branch_pair(
        "I1-d0.1-lb_clip",
        "I2-d0.1-lb_clip",
        _loader,
        source_checkpoint_id="source.pt",
    )
    assert pair is not None
    assert calls == [
        (
            "I1-d0.1-lb_clip",
            "I2-d0.1-lb_clip",
            {"source_checkpoint_id": "source.pt"},
        )
    ]
    with pytest.raises(MatrixError):
        scheduler.construct_branch_pair(
            "I1-d0.1-lb_clip", "I2-d0.2-lb_clip", _loader
        )
