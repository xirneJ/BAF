import copy
import sys
import types

import torch

for _name in (
    "torchvision",
    "torchvision.transforms",
    "torchvision.transforms.functional",
    "torchvision.utils",
    "wandb",
):
    _module = types.ModuleType(_name)
    sys.modules.setdefault(_name, _module)
sys.modules["torchvision"].transforms = sys.modules["torchvision.transforms"]
sys.modules["torchvision.transforms"].functional = sys.modules["torchvision.transforms.functional"]
sys.modules["torchvision"].utils = sys.modules["torchvision.utils"]

from src.experiment.budget import BudgetTracker, UpdateStatus
from src.experiment.rng_protocol import IndependentRNGProtocol
from src.utils.logging_utils import TrainingStats


def test_training_stats_checkpoints_rng_and_budget_state():
    rng = IndependentRNGProtocol(seed=5, rank=0, attempt=2, microbatch=1)
    rng.draw("noise", (4,))
    budget = BudgetTracker()
    for _ in range(3):
        attempt = budget.begin_attempt()
        budget.record_attempt(attempt, UpdateStatus.SUCCESS, ema_updated=True, optimizer_step=True)

    stats = TrainingStats(
        cur_nimg=17,
        cur_step=3,
        attempts=budget.state.attempts,
        successful_updates=budget.state.successful_updates,
        next_attempt_id=budget.state.next_attempt_id,
        ema_updates=budget.state.ema_updates,
        rng_protocol_state=rng.state_dict(),
        budget_state=budget.state_dict(),
    )
    snapshot = {"stats": copy.deepcopy(stats.__dict__)}
    restored = TrainingStats.init_from_snapshot(snapshot, resume_whole_state=True)
    assert restored.attempts == 3
    assert restored.successful_updates == 3
    assert restored.budget_state == budget.state_dict()
    assert restored.rng_protocol_state["protocol_version"] == rng.version

    restored_rng = IndependentRNGProtocol(seed=5, rank=0, attempt=2, microbatch=1)
    restored_rng.load_state_dict(restored.rng_protocol_state)
    assert torch.equal(
        rng.draw("data", (8,)),
        restored_rng.draw("data", (8,)),
    )
