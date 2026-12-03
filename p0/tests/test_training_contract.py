import copy
from types import SimpleNamespace

import torch

from src.training.training_contract import (
    build_training_contract,
    optimizer_state_steps,
    read_optimizer_contract,
    validate_contract,
)


def _cfg(**overrides):
    model = SimpleNamespace(
        optim=SimpleNamespace(class_name="torch.optim.Adam"),
        grad_clip=SimpleNamespace(norm=16.0, value=None, fsdp_clip_all_params=True),
        autocast=True,
        act_dtype="bfloat16",
        use_autocast_grad_scaler=False,
        loss_scaling=1.0,
    )
    training = SimpleNamespace(
        grad_nan_to_num=True, dp=SimpleNamespace(strategy="ddp")
    )
    loss = SimpleNamespace(gradient_compensation={"enabled": True, "mode": "bgc"})
    for key, value in overrides.items():
        target, attr = key.split("__", 1)
        setattr(locals()[target], attr, value)
    return SimpleNamespace(model=model, training=training, loss=loss)


def _optimizer():
    p1 = torch.nn.Parameter(torch.zeros(4, dtype=torch.float64))
    p2 = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    return torch.optim.Adam(
        [
            {"params": [p1], "lr": 1e-4, "weight_decay": 0.0},
            {"params": [p2], "lr": 5e-5, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
    )


def test_contract_reads_actual_optimizer_and_config():
    optimizer = _optimizer()
    batch_info = SimpleNamespace(num_accum_rounds=8, batch_size=256, batch_gpu=32)
    contract = build_training_contract(
        _cfg(), optimizer=optimizer, data_batch_info=batch_info
    )
    assert contract.optimizer_class.endswith("Adam")
    assert contract.optimizer_groups[0].lr == 1e-4
    assert contract.optimizer_groups[1].lr == 5e-5
    assert contract.optimizer_groups[0].betas == [0.9, 0.95]
    assert contract.optimizer_groups[0].eps == 1e-8
    assert contract.grad_clip_norm == 16.0
    assert contract.grad_nan_to_num is True
    assert contract.amp_autocast is True
    assert contract.amp_act_dtype == "bfloat16"
    assert contract.grad_scaler_enabled is False
    assert contract.num_accum_rounds == 8
    assert contract.optimizer_weight_decay_mode == "coupled"
    assert contract.training_stats_step is None
    assert contract.optimizer_state_steps == [None, None]
    result = validate_contract(contract)
    assert result["errors"] == []


def test_contract_uses_real_scaler_and_explicit_training_step():
    class FakeScaler:
        def is_enabled(self):
            return True

    contract = build_training_contract(
        _cfg(),
        optimizer=_optimizer(),
        grad_scaler=FakeScaler(),
        training_stats_step=7,
    )
    assert contract.grad_scaler_enabled is True
    assert contract.grad_scaler_class is not None
    assert contract.grad_scaler_class.endswith("FakeScaler")
    assert contract.training_stats_step == 7
    assert contract.optimizer_state_steps == [None, None]


def test_contract_does_not_infer_scaler_from_config():
    contract = build_training_contract(
        _cfg(model__use_autocast_grad_scaler=True), optimizer=_optimizer()
    )
    assert contract.grad_scaler_enabled is False
    assert contract.grad_scaler_class is None
    assert any("GradScaler" in note for note in contract.notes)


def test_contract_records_adamw_decoupled_mode():
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = torch.optim.AdamW([p], lr=1e-4, weight_decay=0.01)
    contract = build_training_contract(_cfg(), optimizer=optimizer)
    assert contract.optimizer_weight_decay_mode == "decoupled"


def test_contract_step_reader_does_not_mutate_optimizer():
    optimizer = _optimizer()
    for group in optimizer.param_groups:
        for param in group["params"]:
            optimizer.state[param]["step"] = torch.tensor(3.0)
    before = copy.deepcopy(optimizer.state_dict())
    steps = optimizer_state_steps(optimizer)
    assert steps == [3, 3]
    after = optimizer.state_dict()
    assert before["state"].keys() == after["state"].keys()
    for key in before["state"]:
        assert torch.equal(before["state"][key]["step"], after["state"][key]["step"])


def test_contract_validation_flags_autocast_loss_scaling_conflict():
    contract = build_training_contract(
        _cfg(model__loss_scaling=2.0), optimizer=_optimizer()
    )
    result = validate_contract(contract)
    assert any("loss_scaling" in err for err in result["errors"])


def test_read_optimizer_contract_groups():
    groups = read_optimizer_contract(_optimizer())
    assert [g.index for g in groups] == [0, 1]
    assert groups[0].num_params == 1
    assert groups[1].num_params == 1
