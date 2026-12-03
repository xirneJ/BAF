"""CPU contract test that composes the P0-C modules used by the training path."""

import copy
import sys
import types

import torch

sys.modules.setdefault("wandb", types.ModuleType("wandb"))
_lpips = types.ModuleType("lpips")
_lpips.LPIPS = object
sys.modules.setdefault("lpips", _lpips)

from src.experiment.budget import BudgetTracker, UpdateStatus, classify_update_status
from src.experiment.rng_protocol import IndependentRNGProtocol, use_rng_protocol
from src.experiment.scheduler import BudgetPlan, ExperimentScheduler, Stage
from src.structs import EasyDict
from src.training.loss import sample_logit_norm_time


def _time_sample(protocol):
    cfg = EasyDict(scale=1.0, location=0.0, eps=0.0, timestep_distrib_type="logit_norm")
    with use_rng_protocol(protocol):
        return sample_logit_norm_time(cfg, (8,), device="cpu")


def test_minimal_training_pipeline_contract_is_composable():
    # Configuration and P3 dependency are resolved from the frozen matrix.
    budget = BudgetPlan(
        n_pilot=10, n_pre=100, n_main=500, n_post=400, n_confirm=100
    )
    scheduler = ExperimentScheduler(budget=budget)
    p3 = scheduler.plan_stage(Stage.P3)
    i1 = next(run for run in p3 if scheduler.by_id[run.config_id].category.value == "I1")
    i2 = next(run for run in p3 if scheduler.by_id[run.config_id].category.value == "I2")
    assert scheduler.checkpoint_dependency(i1.config_id).source_config_id == (
        scheduler.checkpoint_dependency(i2.config_id).source_config_id
    )

    # A real attempt uses its own stable RNG coordinates and budget record.
    tracker = BudgetTracker()
    attempt = tracker.begin_attempt()
    protocol = IndependentRNGProtocol(seed=7, rank=0, attempt=attempt, microbatch=0)
    first_time = _time_sample(protocol)
    second_protocol = IndependentRNGProtocol(seed=7, rank=0, attempt=attempt, microbatch=0)
    assert torch.equal(first_time, _time_sample(second_protocol))

    tracker.record_attempt(attempt, UpdateStatus.SUCCESS, optimizer_step=True)
    assert tracker.state.successful_updates == 1
    assert classify_update_status(optimizer_stepped=True) == UpdateStatus.SUCCESS

    # Checkpoint round-trip restores the logical RNG/budget cursor.
    rng_state = copy.deepcopy(protocol.state_dict())
    budget_state = copy.deepcopy(tracker.state_dict())
    restored_rng = IndependentRNGProtocol(seed=7, rank=0, attempt=attempt, microbatch=0)
    restored_rng.load_state_dict(rng_state)
    restored_budget = BudgetTracker()
    restored_budget.load_state_dict(budget_state)
    assert restored_budget.state.successful_updates == 1
    assert torch.equal(_time_sample(restored_rng), _time_sample(protocol))
