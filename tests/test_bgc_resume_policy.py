import copy
import hashlib
import importlib.util
import json
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

try:
    import beartype  # noqa: F401
except ModuleNotFoundError:
    beartype_stub = types.ModuleType("beartype")
    beartype_stub.beartype = lambda function: function
    sys.modules["beartype"] = beartype_stub

from torch.utils.data import DataLoader, TensorDataset

from src.training import resume_policy as rp

_stateful_path = Path(__file__).resolve().parents[1] / "src" / "data" / "stateful.py"
_stateful_spec = importlib.util.spec_from_file_location("_stateful_under_test", _stateful_path)
_stateful_module = importlib.util.module_from_spec(_stateful_spec)
assert _stateful_spec.loader is not None
_stateful_spec.loader.exec_module(_stateful_module)
StatefulInfiniteDataloader = _stateful_module.StatefulInfiniteDataloader


class _StatefulDataloader:
    def __init__(self):
        self.cursor = 0

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state):
        self.cursor = state["cursor"]


class _FakeData:
    def __init__(self, cursor=0):
        self.dataloader = _StatefulDataloader()
        self.dataloader.cursor = cursor


def _make_model():
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    ema = copy.deepcopy(model)
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    return model, ema


def _make_optimizer(model):
    first = [model[0].weight, model[0].bias]
    second = [model[1].weight, model[1].bias]
    optimizer = torch.optim.AdamW(
        [
            {"params": first, "lr": 1e-3, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.0},
            {"params": second, "lr": 1e-3, "betas": (0.8, 0.99), "eps": 1e-6, "weight_decay": 0.1, "amsgrad": True},
        ]
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
    scaler = torch.amp.GradScaler(enabled=False)
    return SimpleNamespace(optimizer=optimizer, lr_scheduler=scheduler, grad_scaler=scaler)


def _train_steps(model, optimizers, steps=2):
    for _ in range(steps):
        optimizers.optimizer.zero_grad(set_to_none=True)
        loss = model(torch.ones(2, 4)).square().mean()
        loss.backward()
        if optimizers.grad_scaler is None:
            optimizers.optimizer.step()
        else:
            optimizers.grad_scaler.step(optimizers.optimizer)
            optimizers.grad_scaler.update()
        optimizers.lr_scheduler.step()


def _make_checkpoint(tmp_path):
    model, ema = _make_model()
    optimizers = _make_optimizer(model)
    _train_steps(model, optimizers)
    data = _FakeData(cursor=17)
    rng_state = rp.capture_rng_state()
    data_state = rp.capture_data_state(data)
    rp.register_named_generator("test_generator", torch.Generator().manual_seed(123))
    try:
        named_rng_state = rp.capture_rng_state()
    finally:
        pass
    metadata = {
        "schema_version": rp.CHECKPOINT_SCHEMA_VERSION,
        "resume_protocol_version": rp.CHECKPOINT_SCHEMA_VERSION,
        "checkpoint_id": "source-checkpoint",
        "source_checkpoint_id": None,
        "source_checkpoint_sha256": None,
        "optimizer_type": type(optimizers.optimizer).__name__,
        "optimizer_signature": rp.optimizer_signature(optimizers.optimizer),
        "world_size": 1,
    }
    snapshot = {
        "net": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizers.optimizer.state_dict(),
        "lr_scheduler": optimizers.lr_scheduler.state_dict(),
        "grad_scaler": optimizers.grad_scaler.state_dict(),
        "checkpoint_meta": metadata,
        "rng_states": [named_rng_state],
        "data_state": data_state,
        "stats": {
            "cur_nimg": 123,
            "cur_tick": 4,
            "cur_step": 7,
            "best_metric_value": 1.0,
            "best_metric_step": 3,
            "best_metric_nimg": 100,
            "snapshot_descs": {},
            "attempts": 9,
            "successful_updates": 7,
            "next_attempt_id": 10,
        },
    }
    checkpoint_path = str(tmp_path / "source.pt")
    rp.write_checkpoint_file(checkpoint_path, snapshot, metadata)
    return checkpoint_path, model, ema, optimizers, data, snapshot


def test_rng_state_roundtrip_including_named_generator():
    rp.clear_named_generators()
    rp.register_named_generator("test", torch.Generator().manual_seed(5))
    random.seed(11)
    np.random.seed(12)
    torch.manual_seed(13)
    state = rp.capture_rng_state()
    expected = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    random.random()
    np.random.rand()
    torch.rand(1)
    with torch.no_grad():
        torch.rand(1)
    rp.restore_rng_state(state)
    actual = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert actual == pytest.approx(expected)
    rp.clear_named_generators()


def test_optimizer_reset_clears_all_adam_history_and_preserves_groups():
    model, _ = _make_model()
    optimizers = _make_optimizer(model)
    _train_steps(model, optimizers)
    signature = rp.optimizer_signature(optimizers.optimizer)
    assert optimizers.optimizer.state
    rp.reset_adam_state(optimizers.optimizer)
    assert not optimizers.optimizer.state
    assert rp.optimizer_signature(optimizers.optimizer) == signature


def test_checkpoint_hash_manifest_and_corruption_detection(tmp_path):
    checkpoint_path, *_ = _make_checkpoint(tmp_path)
    snapshot, manifest = rp.read_checkpoint_file(
        checkpoint_path, require_manifest=True
    )
    assert manifest["schema_version"] == rp.CHECKPOINT_SCHEMA_VERSION
    assert manifest["checkpoint_sha256"] == rp._sha256_file(checkpoint_path)
    assert snapshot["checkpoint_meta"]["checkpoint_id"] == "source-checkpoint"

    with open(checkpoint_path, "ab") as handle:
        handle.write(b"corruption")
    with pytest.raises(rp.CheckpointIntegrityError):
        rp.read_checkpoint_file(checkpoint_path, require_manifest=True)

    missing_manifest = str(tmp_path / "no_manifest.pt")
    torch.save({"net": {}}, missing_manifest)
    with pytest.raises(rp.CheckpointIntegrityError):
        rp.read_checkpoint_file(missing_manifest, require_manifest=True)


def test_i2_restores_optimizer_groups_and_adam_history(tmp_path):
    checkpoint_path, source_model, source_ema, source_optimizers, source_data, snapshot = _make_checkpoint(tmp_path)
    model, ema = _make_model()
    optimizers = _make_optimizer(model)

    rp.validate_optimizer_signature(
        optimizers.optimizer, snapshot["checkpoint_meta"]["optimizer_signature"]
    )
    rp.load_optimizer_state(
        optimizers.optimizer, snapshot["optimizer"], policy="restore"
    )

    for parameter in model.parameters():
        state = optimizers.optimizer.state[parameter]
        assert "step" in state
        assert "exp_avg" in state
        assert "exp_avg_sq" in state
    assert rp.optimizer_signature(optimizers.optimizer) == rp.optimizer_signature(
        source_optimizers.optimizer
    )
    optimizers.lr_scheduler.load_state_dict(snapshot["lr_scheduler"])
    optimizers.grad_scaler.load_state_dict(snapshot["grad_scaler"])
    rp.restore_data_state(_FakeData(), snapshot["data_state"], required=True)
    rp.restore_rng_state(snapshot["rng_states"][0])


def test_i1_resets_adam_but_preserves_groups_and_non_adam_state(tmp_path):
    checkpoint_path, source_model, source_ema, source_optimizers, source_data, snapshot = _make_checkpoint(tmp_path)
    model, ema = _make_model()
    optimizers = _make_optimizer(model)

    rp.validate_optimizer_signature(
        optimizers.optimizer, snapshot["checkpoint_meta"]["optimizer_signature"]
    )
    rp.load_optimizer_state(
        optimizers.optimizer, snapshot["optimizer"], policy="reset_adam"
    )

    # Simulate the non-Adam parts of I1 restore.
    model.load_state_dict(snapshot["net"])
    ema.load_state_dict(snapshot["ema"])
    optimizers.lr_scheduler.load_state_dict(snapshot["lr_scheduler"])
    optimizers.grad_scaler.load_state_dict(snapshot["grad_scaler"])
    restored_data = _FakeData()
    rp.restore_data_state(restored_data, snapshot["data_state"], required=True)

    for name, source_tensor in source_model.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], source_tensor)
    for name, source_tensor in source_ema.state_dict().items():
        torch.testing.assert_close(ema.state_dict()[name], source_tensor)
    assert restored_data.dataloader.cursor == 17
    assert not optimizers.optimizer.state
    assert rp.optimizer_signature(optimizers.optimizer) == rp.optimizer_signature(
        source_optimizers.optimizer
    )
    rp.restore_rng_state(snapshot["rng_states"][0])


def test_i1_i2_branch_consistency_and_source_checkpoint_immutability(tmp_path):
    checkpoint_path, *_ = _make_checkpoint(tmp_path)
    before = rp._sha256_file(checkpoint_path)

    snap_i1, _ = rp.read_checkpoint_file(checkpoint_path, require_manifest=True)
    snap_i2, _ = rp.read_checkpoint_file(checkpoint_path, require_manifest=True)
    rp.assert_non_adam_state_equal(snap_i1, snap_i2)
    assert snap_i1["net"].keys() == snap_i2["net"].keys()
    assert snap_i1["ema"].keys() == snap_i2["ema"].keys()
    assert snap_i1["checkpoint_meta"]["checkpoint_id"] == snap_i2["checkpoint_meta"]["checkpoint_id"]
    assert rp._sha256_file(checkpoint_path) == before

    corrupted = copy.deepcopy(snap_i2)
    first_key = next(iter(corrupted["net"]))
    corrupted["net"][first_key] = corrupted["net"][first_key] + 1
    with pytest.raises(rp.ResumePolicyError):
        rp.assert_non_adam_state_equal(snap_i1, corrupted)


def test_missing_rng_or_data_state_fails_required_restore(tmp_path):
    checkpoint_path, *_ = _make_checkpoint(tmp_path)
    snapshot, _ = rp.read_checkpoint_file(checkpoint_path, require_manifest=True)
    del snapshot["rng_states"]
    rp.write_checkpoint_file(checkpoint_path, snapshot, snapshot["checkpoint_meta"])

    snapshot, _ = rp.read_checkpoint_file(checkpoint_path, require_manifest=True)
    with pytest.raises(rp.CheckpointIntegrityError):
        rp.restore_rank_rng_state(snapshot.get("rng_states"), 0)
    with pytest.raises(rp.UnsupportedStateError):
        rp.restore_data_state(_FakeData(), {"supported": False}, required=True)


def test_legacy_checkpoint_without_manifest_still_loads_through_legacy_reader(tmp_path):
    path = str(tmp_path / "legacy.pt")
    torch.save({"net": {}, "ema": None}, path)
    snapshot, manifest = rp.read_checkpoint_file(path, require_manifest=False)
    assert manifest is None
    assert snapshot["net"] == {}


def test_resume_policy_validation_rejects_inconsistent_combinations():
    rp.validate_resume_policy(
        resume_policy="i1",
        optimizer_state_policy="reset_adam",
        model_policy="restore",
        ema_policy="restore",
        scheduler_policy="restore",
        grad_scaler_policy="restore",
        progress_policy="restore",
        data_policy="restore",
        rng_policy="restore",
    )
    with pytest.raises(rp.ResumePolicyError):
        rp.validate_resume_policy(
            resume_policy="i1",
            optimizer_state_policy="restore",
            model_policy="restore",
            ema_policy="restore",
            scheduler_policy="restore",
            grad_scaler_policy="restore",
            progress_policy="restore",
            data_policy="restore",
            rng_policy="restore",
        )
    with pytest.raises(rp.ResumePolicyError):
        rp.validate_resume_policy(
            resume_policy="i2",
            optimizer_state_policy="restore",
            model_policy="restore",
            ema_policy="restore",
            scheduler_policy="restore",
            grad_scaler_policy="restore",
            progress_policy="restore",
            data_policy="restore",
            rng_policy="legacy",
        )


def test_optimizer_group_mismatch_is_rejected():
    model, _ = _make_model()
    source_optimizers = _make_optimizer(model)
    signature = rp.optimizer_signature(source_optimizers.optimizer)

    other_model, _ = _make_model()
    other_optimizers = _make_optimizer(other_model)
    other_optimizers.optimizer.param_groups[1]["betas"] = (0.7, 0.8)
    with pytest.raises(rp.ResumePolicyError):
        rp.validate_optimizer_signature(other_optimizers.optimizer, signature)


def test_stateful_infinite_dataloader_restores_exact_next_batch():
    torch.manual_seed(2024)
    dataset = TensorDataset(torch.arange(10))
    loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)
    source = StatefulInfiniteDataloader(loader)
    for _ in range(3):
        next(source)
    source_state = source.state_dict()
    expected_next = int(next(source)[0][0])

    torch.manual_seed(999)  # deliberately different current RNG
    restored = StatefulInfiniteDataloader(DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0))
    restored.load_state_dict(source_state)
    assert int(next(restored)[0][0]) == expected_next

    # The source state is JSON-compatible except for the Torch RNG tensor,
    # which is serialized by torch.save in a checkpoint.
    assert source_state["position"] == 3
    assert source_state["epoch"] == 0
    assert isinstance(source_state["epoch_start_rng_state"], torch.Tensor)


def test_capture_and_restore_data_state_uses_stateful_iterator():
    data = SimpleNamespace(iterator=StatefulInfiniteDataloader(
        DataLoader(TensorDataset(torch.arange(6)), batch_size=2, shuffle=False)
    ))
    next(data.iterator)
    next(data.iterator)
    state = rp.capture_data_state(data)
    assert state["supported"] is True
    assert state["source"] == "iterator"
    assert state["state"]["position"] == 2

    restored_data = SimpleNamespace(iterator=StatefulInfiniteDataloader(
        DataLoader(TensorDataset(torch.arange(6)), batch_size=2, shuffle=False)
    ))
    rp.restore_data_state(restored_data, state, required=True)
    assert restored_data.iterator.state_dict()["position"] == 2


def test_stateful_dataloader_fails_closed_for_multi_worker_restore():
    class _UnsupportedLoader:
        num_workers = 2
        persistent_workers = False
        batch_size = 2
        drop_last = True
        dataset = list(range(4))

        def __iter__(self):
            return iter([])

        def __len__(self):
            return 2

    wrapper = StatefulInfiniteDataloader(_UnsupportedLoader())
    state = wrapper.state_dict()
    assert state["strict_supported"] is False
    with pytest.raises(ValueError, match="not strictly restorable"):
        wrapper.load_state_dict(state)

    data = SimpleNamespace(
        iterator=StatefulInfiniteDataloader(_UnsupportedLoader())
    )
    data_state = rp.capture_data_state(data)
    with pytest.raises(rp.UnsupportedStateError):
        rp.restore_data_state(data, data_state, required=True)


def test_rank_local_rng_states_are_not_swapped():
    torch.manual_seed(101)
    random.seed(101)
    np.random.seed(101)
    rank0_state = rp.capture_rng_state()
    rank0_expected = (float(torch.rand(1)), random.random(), float(np.random.rand()))

    torch.manual_seed(202)
    random.seed(202)
    np.random.seed(202)
    rank1_state = rp.capture_rng_state()
    rank1_expected = (float(torch.rand(1)), random.random(), float(np.random.rand()))

    rp.restore_rank_rng_state([rank0_state, rank1_state], 0)
    rank0_actual = (float(torch.rand(1)), random.random(), float(np.random.rand()))
    assert rank0_actual == pytest.approx(rank0_expected)

    rp.restore_rank_rng_state([rank0_state, rank1_state], 1)
    rank1_actual = (float(torch.rand(1)), random.random(), float(np.random.rand()))
    assert rank1_actual == pytest.approx(rank1_expected)
    assert rank0_actual != pytest.approx(rank1_actual)

    with pytest.raises(rp.ResumePolicyError):
        rp.restore_rank_rng_state([rank0_state, rank1_state], 2)


def test_i1_resume_config_ignores_legacy_allow_missing_extra_state():
    from src.structs import ResumeConfig

    config = ResumeConfig.from_ckpt(
        "unused.pt",
        {
            "whole_state": True,
            "resume_policy": "i1",
            "optimizer_state_policy": "reset_adam",
            "progress_policy": "restore",
            "data_policy": "restore",
            "rng_policy": "restore",
        },
        allow_missing_extra_state=True,
    )
    assert config.resume_policy == "i1"
    assert config.allow_missing_optim is False
    assert config.allow_missing_ema is False
    assert config.allow_missing_stats is False


def test_i1_and_i2_first_step_have_expected_optimizer_history(tmp_path):
    checkpoint_path, source_model, source_ema, source_optimizers, source_data, snapshot = _make_checkpoint(tmp_path)
    source_state = copy.deepcopy(snapshot["optimizer"])
    source_steps = [
        int(source_state["state"][index]["step"].item())
        for index in range(len(source_state["param_groups"][0]["params"]))
    ]

    i1_model, i1_ema = _make_model()
    i1_optimizers = _make_optimizer(i1_model)
    rp.load_optimizer_state(i1_optimizers.optimizer, source_state, policy="reset_adam")
    i1_model.load_state_dict(snapshot["net"])
    i1_model.zero_grad(set_to_none=True)
    i1_model(torch.ones(2, 4)).square().mean().backward()
    i1_optimizers.optimizer.step()

    i2_model, i2_ema = _make_model()
    i2_optimizers = _make_optimizer(i2_model)
    rp.load_optimizer_state(i2_optimizers.optimizer, source_state, policy="restore")
    i2_model.load_state_dict(snapshot["net"])
    i2_model.zero_grad(set_to_none=True)
    i2_model(torch.ones(2, 4)).square().mean().backward()
    i2_optimizers.optimizer.step()

    for parameter in i1_model.parameters():
        assert int(i1_optimizers.optimizer.state[parameter]["step"].item()) == 1
    for parameter in i2_model.parameters():
        assert int(i2_optimizers.optimizer.state[parameter]["step"].item()) == 3
    assert source_steps
    assert rp.optimizer_signature(i1_optimizers.optimizer) == rp.optimizer_signature(
        i2_optimizers.optimizer
    )
    assert any(
        "max_exp_avg_sq" in i2_optimizers.optimizer.state[parameter]
        for parameter in i2_model[1].parameters()
    )


def test_restore_loaded_rank_rng_state_after_post_load_consumers(monkeypatch):
    import sys
    import types

    try:
        import wandb  # noqa: F401
    except ModuleNotFoundError:
        sys.modules.setdefault("wandb", types.ModuleType("wandb"))
    from src.training import network_utils

    expected = rp.capture_rng_state()
    network_utils._LAST_LOADED_RNG_STATES = [expected]
    # Simulate post-load initialization consuming the global RNG.
    random.random()
    np.random.rand()
    torch.rand(3)
    network_utils.restore_loaded_rank_rng_state()
    restored = rp.capture_rng_state()
    assert restored["python"] == expected["python"]
    assert np.array_equal(restored["numpy"][1], expected["numpy"][1])
    assert torch.equal(restored["torch_cpu"], expected["torch_cpu"])
