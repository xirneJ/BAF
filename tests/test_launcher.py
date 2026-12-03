import pytest

from src.experiment.config_matrix import build_53_config_matrix
from src.experiment.launcher import ExperimentLauncher, LauncherError
from src.experiment.scheduler import BudgetPlan, ExperimentScheduler, Stage


def _scheduler():
    return ExperimentScheduler(
        budget=BudgetPlan(n_pilot=10, n_pre=100, n_main=500, n_post=400, n_confirm=100)
    )


def _commands(configs):
    return {config.config_id: f"true # {config.config_id}" for config in configs}


def test_launcher_plans_all_53_and_skips_completed(tmp_path):
    scheduler = _scheduler()
    commands = _commands(scheduler.configs)
    state_path = str(tmp_path / "launcher.json")
    launcher = ExperimentLauncher(
        scheduler, state_path=state_path, command_map=commands
    )
    plan = launcher.build_plan(dry_run=True)
    assert len(plan) == 53
    first = plan[0]
    launcher.mark_started(first["config_id"], Stage(first["stage"]), first["command"])
    launcher.mark_completed(first["config_id"], successful_updates=500)
    plan2 = launcher.build_plan(dry_run=True)
    assert any(item["config_id"] == first["config_id"] and item.get("skip") for item in plan2)
    with pytest.raises(LauncherError):
        launcher.mark_completed(first["config_id"], successful_updates=500)


def test_launcher_resume_and_duplicate_rejection(tmp_path):
    scheduler = _scheduler()
    commands = _commands(scheduler.configs)
    launcher = ExperimentLauncher(
        scheduler, state_path=str(tmp_path / "launcher.json"), command_map=commands
    )
    config_id = scheduler.plan_stage(Stage.P1)[0].config_id
    launcher.mark_started(config_id, Stage.P1)
    launcher.mark_interrupted(config_id)
    assert launcher.can_start(config_id)
    launcher.mark_started(config_id, Stage.P1)
    with pytest.raises(LauncherError):
        launcher.mark_started(config_id, Stage.P1)


def test_launcher_state_persists_and_dependency_is_checked(tmp_path):
    scheduler = _scheduler()
    commands = _commands(scheduler.configs)
    state_path = str(tmp_path / "launcher.json")
    launcher = ExperimentLauncher(
        scheduler, state_path=state_path, command_map=commands
    )
    config_id = next(
        run.config_id
        for run in scheduler.plan_stage(Stage.P3)
        if scheduler.by_id[run.config_id].category.value == "I1"
    )
    launcher.mark_started(config_id, Stage.P3)
    launcher.mark_completed(config_id, successful_updates=400)
    reloaded = ExperimentLauncher(
        scheduler, state_path=state_path, command_map=commands
    )
    assert reloaded.state.runs[config_id].status == "completed"

    dependency = scheduler.checkpoint_dependency(
        config_id,
        required_checkpoint_id="wrong.pt",
        required_checkpoint_sha256="a" * 64,
    )
    with pytest.raises(Exception):
        dependency.validate_manifest(
            {"checkpoint_id": "other.pt", "checkpoint_sha256": "a" * 64}
        )
    assert dependency.source_config_id.startswith("U-")
