import copy
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from torch import nn

# Runtime-only optional dependencies needed to import the real training module.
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

from src.structs import EasyDict, Nets, Optimizers, ResumeConfig
from src.training import network_utils
from src.training import resume_policy as rp
from src.utils.logging_utils import TrainingStats


class _FakeIterator:
    def __init__(self, position=0):
        self.position = position

    def state_dict(self):
        return {"position": self.position}

    def load_state_dict(self, state):
        self.position = state["position"]


class _FakeDataLoader:
    def __init__(self):
        self.cursor = 0

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state):
        self.cursor = state["cursor"]


class _FakeData:
    def __init__(self, position=7, cursor=3):
        self.dataloader = _FakeDataLoader()
        self.dataloader.cursor = cursor
        self.iterator = _FakeIterator(position)


class _Config:
    def __init__(self, output_dir):
        self.output_dir = str(output_dir)
        self.model = EasyDict({"is_lgm": False})
        self.training = EasyDict(
            {
                "seed": 0,
                "dp": EasyDict({"strategy": None}),
                "resume": EasyDict(
                    {
                        "resize_tokens_posenc": False,
                        "reinit_new_params": False,
                        "resume_policy": "legacy",
                        "optimizer_state_policy": "restore",
                        "model_policy": "restore",
                        "ema_policy": "restore",
                        "scheduler_policy": "restore",
                        "grad_scaler_policy": "restore",
                        "progress_policy": "legacy",
                        "data_policy": "legacy",
                        "rng_policy": "legacy",
                        "checkpoint_id": "integration-source",
                        "source_checkpoint_id": None,
                        "source_checkpoint_sha256": None,
                    }
                ),
            }
        )
        self.loss = EasyDict({"gradient_compensation": None})

    def to_dict(self):
        return {
            "model": dict(self.model),
            "training": {
                "seed": self.training.seed,
                "dp": dict(self.training.dp),
                "resume": dict(self.training.resume),
            },
            "loss": dict(self.loss),
        }


def _make_modules():
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    ema = copy.deepcopy(model)
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [model[0].weight, model[0].bias],
                "lr": 1e-3,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "weight_decay": 0.0,
            },
            {
                "params": [model[1].weight, model[1].bias],
                "lr": 1e-3,
                "betas": (0.8, 0.99),
                "eps": 1e-6,
                "weight_decay": 0.1,
                "amsgrad": True,
            },
        ]
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
    scaler = torch.amp.GradScaler(enabled=False)
    return model, ema, Optimizers(optimizer=optimizer, lr_scheduler=scheduler, grad_scaler=scaler)


def _train(model, optimizers, steps=2):
    for _ in range(steps):
        optimizers.optimizer.zero_grad(set_to_none=True)
        model(torch.ones(2, 4)).square().mean().backward()
        optimizers.optimizer.step()
        optimizers.lr_scheduler.step()


def _stats():
    return TrainingStats(
        cur_nimg=123,
        cur_tick=4,
        cur_step=7,
        attempts=9,
        successful_updates=7,
        next_attempt_id=10,
        ema_updates=6,
    )


def _make_source(tmp_path, monkeypatch):
    monkeypatch.setattr(
        network_utils.misc,
        "check_ddp_consistency",
        lambda *args, **kwargs: None,
    )
    model, ema, optimizers = _make_modules()
    _train(model, optimizers)
    cfg = _Config(tmp_path)
    data = _FakeData(position=7, cursor=3)
    stats = _stats()
    checkpoint_path = str(tmp_path / "source.pt")
    network_utils.save_snapshot(
        cfg,
        Nets(net=model, ema=ema),
        optimizers,
        data,
        stats,
        vis={},
        snapshot_path=checkpoint_path,
        reason="test",
    )
    return checkpoint_path, cfg, model, ema, optimizers, data, stats


def _resume_config(checkpoint_path, policy):
    return ResumeConfig(
        ckpt_path=checkpoint_path,
        whole_state=True,
        resume_policy=policy,
        optimizer_state_policy="reset_adam" if policy == "i1" else "restore",
        progress_policy="restore",
        data_policy="restore",
        rng_policy="restore",
    )


def _run_load(tmp_path, monkeypatch, policy):
    checkpoint_path, cfg, source_model, source_ema, source_optimizers, source_data, source_stats = _make_source(
        tmp_path, monkeypatch
    )
    model, ema, optimizers = _make_modules()
    data = _FakeData(position=0, cursor=0)
    snapshot = network_utils.load_states(
        cfg,
        Nets(net=model, ema=ema),
        optimizers,
        _resume_config(checkpoint_path, policy),
        data,
    )
    return {
        "checkpoint_path": checkpoint_path,
        "snapshot": snapshot,
        "model": model,
        "ema": ema,
        "optimizers": optimizers,
        "data": data,
        "source_model": source_model,
        "source_ema": source_ema,
        "source_optimizers": source_optimizers,
        "source_data": source_data,
        "source_stats": source_stats,
        "cfg": cfg,
    }


def test_real_save_snapshot_load_states_i2_restores_non_adam_and_adam(tmp_path, monkeypatch):
    result = _run_load(tmp_path, monkeypatch, "i2")
    model, ema = result["model"], result["ema"]
    optimizers = result["optimizers"]
    data = result["data"]
    snapshot = result["snapshot"]

    for name, value in result["source_model"].state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value)
    for name, value in result["source_ema"].state_dict().items():
        torch.testing.assert_close(ema.state_dict()[name], value)
    assert data.iterator.position == 7
    assert data.dataloader.cursor == 3
    assert optimizers.lr_scheduler.state_dict()["last_epoch"] == 2
    assert all(
        "step" in optimizers.optimizer.state[parameter]
        for parameter in model.parameters()
    )
    assert any(
        "max_exp_avg_sq" in optimizers.optimizer.state[parameter]
        for parameter in model[1].parameters()
    )

    stats = TrainingStats.init_from_snapshot(snapshot, resume_whole_state=True)
    assert stats.attempts == 9
    assert stats.successful_updates == 7
    assert stats.next_attempt_id == 10
    assert stats.ema_updates == 6


def test_real_save_snapshot_load_states_i1_resets_adam(tmp_path, monkeypatch):
    result = _run_load(tmp_path, monkeypatch, "i1")
    model, ema = result["model"], result["ema"]
    optimizers = result["optimizers"]
    data = result["data"]

    for name, value in result["source_model"].state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value)
    for name, value in result["source_ema"].state_dict().items():
        torch.testing.assert_close(ema.state_dict()[name], value)
    assert data.iterator.position == 7
    assert data.dataloader.cursor == 3
    assert not optimizers.optimizer.state
    assert optimizers.lr_scheduler.state_dict()["last_epoch"] == 2
    assert all(
        not optimizers.optimizer.state.get(parameter)
        for parameter in model.parameters()
    )


def test_real_load_states_rejects_missing_manifest_and_corruption(tmp_path, monkeypatch):
    result = _run_load(tmp_path, monkeypatch, "i1")
    checkpoint_path = result["checkpoint_path"]
    manifest_path = checkpoint_path + ".manifest.json"

    # Missing manifest: real load_states must fail.
    import os

    os.remove(manifest_path)
    with pytest.raises(Exception):
        network_utils.load_states(
            result["cfg"],
            Nets(net=result["model"], ema=result["ema"]),
            result["optimizers"],
            _resume_config(checkpoint_path, "i1"),
            _FakeData(),
        )


def test_real_load_states_rejects_corrupted_checkpoint_hash(tmp_path, monkeypatch):
    result = _run_load(tmp_path, monkeypatch, "i2")
    checkpoint_path = result["checkpoint_path"]
    with open(checkpoint_path, "ab") as handle:
        handle.write(b"corruption")
    with pytest.raises(Exception):
        network_utils.load_states(
            result["cfg"],
            Nets(net=result["model"], ema=result["ema"]),
            result["optimizers"],
            _resume_config(checkpoint_path, "i2"),
            _FakeData(),
        )


def test_real_i1_i2_branch_constructor_runs_consistency_check(tmp_path, monkeypatch):
    checkpoint_path, cfg, *_ = _make_source(tmp_path, monkeypatch)
    _snapshot, manifest = rp.read_checkpoint_file(checkpoint_path, require_manifest=True)
    i1_model, i1_ema, i1_optimizers = _make_modules()
    i2_model, i2_ema, i2_optimizers = _make_modules()
    i1_data = _FakeData(position=0, cursor=0)
    i2_data = _FakeData(position=0, cursor=0)
    i1_resume = _resume_config(checkpoint_path, "i1")
    i2_resume = _resume_config(checkpoint_path, "i2")
    from dataclasses import replace

    i1_resume = replace(
        i1_resume,
        source_checkpoint_id=manifest["checkpoint_id"],
        source_checkpoint_sha256=manifest["checkpoint_sha256"],
    )
    i2_resume = replace(
        i2_resume,
        source_checkpoint_id=manifest["checkpoint_id"],
        source_checkpoint_sha256=manifest["checkpoint_sha256"],
    )

    snaps = network_utils.load_i1_i2_branch_pair(
        i1_resume_cfg=i1_resume,
        i1_cfg=cfg,
        i1_nets=Nets(net=i1_model, ema=i1_ema),
        i1_optimizers=i1_optimizers,
        i1_data=i1_data,
        i2_resume_cfg=i2_resume,
        i2_cfg=cfg,
        i2_nets=Nets(net=i2_model, ema=i2_ema),
        i2_optimizers=i2_optimizers,
        i2_data=i2_data,
    )
    assert snaps[0]["checkpoint_meta"]["checkpoint_id"] == "integration-source"
    assert snaps[1]["checkpoint_meta"]["checkpoint_id"] == "integration-source"
    assert not i1_optimizers.optimizer.state
    assert i2_optimizers.optimizer.state
    assert i1_data.iterator.position == i2_data.iterator.position == 7

    with pytest.raises(Exception):
        network_utils.load_i1_i2_branch_pair(
            i1_resume_cfg=_resume_config(checkpoint_path, "i2"),
            i1_cfg=cfg,
            i1_nets=Nets(net=i1_model, ema=i1_ema),
            i1_optimizers=i1_optimizers,
            i1_data=i1_data,
            i2_resume_cfg=i2_resume,
            i2_cfg=cfg,
            i2_nets=Nets(net=i2_model, ema=i2_ema),
            i2_optimizers=i2_optimizers,
            i2_data=i2_data,
        )


def test_branch_constructor_rejects_different_source_paths(tmp_path, monkeypatch):
    first_path, cfg, *_ = _make_source(tmp_path, monkeypatch)
    second_dir = tmp_path / "second"
    second_dir.mkdir()
    second_path, *_ = _make_source(second_dir, monkeypatch)
    _snapshot, first_manifest = rp.read_checkpoint_file(first_path, require_manifest=True)
    _snapshot, second_manifest = rp.read_checkpoint_file(second_path, require_manifest=True)

    from dataclasses import replace

    i1_resume = replace(
        _resume_config(first_path, "i1"),
        source_checkpoint_id=first_manifest["checkpoint_id"],
        source_checkpoint_sha256=first_manifest["checkpoint_sha256"],
    )
    i2_resume = replace(
        _resume_config(second_path, "i2"),
        source_checkpoint_id=second_manifest["checkpoint_id"],
        source_checkpoint_sha256=second_manifest["checkpoint_sha256"],
    )
    model_a, ema_a, opt_a = _make_modules()
    model_b, ema_b, opt_b = _make_modules()
    with pytest.raises(rp.ResumePolicyError):
        network_utils.load_i1_i2_branch_pair(
            i1_resume_cfg=i1_resume,
            i1_cfg=cfg,
            i1_nets=Nets(net=model_a, ema=ema_a),
            i1_optimizers=opt_a,
            i1_data=_FakeData(),
            i2_resume_cfg=i2_resume,
            i2_cfg=cfg,
            i2_nets=Nets(net=model_b, ema=ema_b),
            i2_optimizers=opt_b,
            i2_data=_FakeData(),
        )
