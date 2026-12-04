"""Checkpoint state policies and I1/I2 resume helpers for BGC experiments.

The module is deliberately independent of the training loop.  It provides
explicit state capture/restore primitives so that I1 (weight resume + Adam
reset) and I2 (weight + Adam resume) can be implemented and tested without
silently falling back to a different resume mode.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import uuid
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

CHECKPOINT_SCHEMA_VERSION = "bgc-checkpoint-v1"
CHECKPOINT_MANIFEST_SUFFIX = ".manifest.json"

OptimizerStatePolicy = Literal["restore", "reset_adam"]
StatePolicy = Literal["legacy", "restore"]

_NAMED_GENERATORS: dict[str, torch.Generator] = {}


class ResumePolicyError(RuntimeError):
    """A resume policy is invalid or cannot be applied."""


class CheckpointIntegrityError(RuntimeError):
    """A checkpoint is missing required integrity metadata or has a bad hash."""


class UnsupportedStateError(RuntimeError):
    """A requested state component is not available in the current runtime."""


def validate_resume_policy(
    *,
    resume_policy: str,
    optimizer_state_policy: str,
    model_policy: str,
    ema_policy: str,
    scheduler_policy: str,
    grad_scaler_policy: str,
    progress_policy: str,
    data_policy: str,
    rng_policy: str,
) -> None:
    """Validate an explicit resume policy without silently degrading it."""
    if resume_policy not in ("legacy", "i1", "i2"):
        raise ResumePolicyError(f"Unknown resume_policy: {resume_policy!r}.")
    if optimizer_state_policy not in ("restore", "reset_adam"):
        raise ResumePolicyError(
            f"Unknown optimizer_state_policy: {optimizer_state_policy!r}."
        )
    for name, policy in (
        ("model_policy", model_policy),
        ("ema_policy", ema_policy),
        ("scheduler_policy", scheduler_policy),
        ("grad_scaler_policy", grad_scaler_policy),
    ):
        if policy != "restore":
            raise ResumePolicyError(f"{name} must be 'restore', got {policy!r}.")
    for name, policy in (
        ("progress_policy", progress_policy),
        ("data_policy", data_policy),
        ("rng_policy", rng_policy),
    ):
        if policy not in ("legacy", "restore"):
            raise ResumePolicyError(f"Unknown {name}: {policy!r}.")

    if resume_policy == "i1":
        expected = "reset_adam"
        if optimizer_state_policy != expected:
            raise ResumePolicyError(
                "I1 requires optimizer_state_policy='reset_adam'."
            )
        for name, policy in (
            ("progress_policy", progress_policy),
            ("data_policy", data_policy),
            ("rng_policy", rng_policy),
        ):
            if policy != "restore":
                raise ResumePolicyError(f"I1 requires {name}='restore'.")
    elif resume_policy == "i2":
        if optimizer_state_policy != "restore":
            raise ResumePolicyError(
                "I2 requires optimizer_state_policy='restore'."
            )
        for name, policy in (
            ("progress_policy", progress_policy),
            ("data_policy", data_policy),
            ("rng_policy", rng_policy),
        ):
            if policy != "restore":
                raise ResumePolicyError(f"I2 requires {name}='restore'.")


@dataclass(frozen=True)
class ResumePolicySpec:
    resume_policy: Literal["legacy", "i1", "i2"] = "legacy"
    optimizer_state_policy: OptimizerStatePolicy = "restore"
    model_policy: StatePolicy = "restore"
    ema_policy: StatePolicy = "restore"
    scheduler_policy: StatePolicy = "restore"
    grad_scaler_policy: StatePolicy = "restore"
    progress_policy: StatePolicy = "legacy"
    data_policy: StatePolicy = "legacy"
    rng_policy: StatePolicy = "legacy"

    @property
    def requires_complete_protocol(self) -> bool:
        return self.resume_policy in ("i1", "i2")

    def validate(self) -> None:
        validate_resume_policy(
            resume_policy=self.resume_policy,
            optimizer_state_policy=self.optimizer_state_policy,
            model_policy=self.model_policy,
            ema_policy=self.ema_policy,
            scheduler_policy=self.scheduler_policy,
            grad_scaler_policy=self.grad_scaler_policy,
            progress_policy=self.progress_policy,
            data_policy=self.data_policy,
            rng_policy=self.rng_policy,
        )


def register_named_generator(name: str, generator: torch.Generator) -> None:
    if not isinstance(generator, torch.Generator):
        raise TypeError(f"Expected torch.Generator, got {type(generator)!r}.")
    _NAMED_GENERATORS[name] = generator


def clear_named_generators() -> None:
    _NAMED_GENERATORS.clear()


def capture_rng_state() -> dict[str, Any]:
    """Capture all available RNG states for the current rank."""
    named = {
        name: generator.get_state().clone()
        for name, generator in _NAMED_GENERATORS.items()
    }
    cuda_states = None
    if torch.cuda.is_available():
        cuda_states = [state.clone() for state in torch.cuda.get_rng_state_all()]
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": cuda_states,
        "named_torch": named,
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore RNG state for the current rank.

    Missing required fields or a CUDA state on a non-CUDA runtime fail loudly
    instead of silently using a different random stream.
    """
    required = {"python", "numpy", "torch_cpu", "named_torch"}
    missing = required - set(state)
    if missing:
        raise CheckpointIntegrityError(f"RNG state is missing fields: {sorted(missing)}.")

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])

    cuda_states = state.get("torch_cuda")
    if cuda_states is not None:
        if not torch.cuda.is_available():
            raise UnsupportedStateError(
                "Checkpoint contains CUDA RNG state but CUDA is not available."
            )
        if len(cuda_states) != torch.cuda.device_count():
            raise ResumePolicyError(
                "CUDA RNG state device count does not match the current runtime."
            )
        torch.cuda.set_rng_state_all(cuda_states)

    named = state["named_torch"]
    if not isinstance(named, dict):
        raise CheckpointIntegrityError("named_torch RNG state must be a dict.")
    if set(named) != set(_NAMED_GENERATORS):
        raise ResumePolicyError(
            "Registered named generator set does not match the checkpoint: "
            f"checkpoint={sorted(named)}, current={sorted(_NAMED_GENERATORS)}."
        )
    for name, generator_state in named.items():
        _NAMED_GENERATORS[name].set_state(generator_state)


def collect_rank_rng_states() -> list[dict[str, Any]] | None:
    """Collect rank-local RNG states, or return one local state without DDP."""
    state = capture_rng_state()
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return [state]
    world_size = torch.distributed.get_world_size()
    if world_size <= 1:
        return [state]
    gathered: list[dict[str, Any] | None] = [None] * world_size
    torch.distributed.all_gather_object(gathered, state)
    return [item for item in gathered if item is not None]


def collect_rank_rng_protocol_states(
    local_state: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Collect every rank's five-stream RNG state before rank 0 saves.

    The aggregate stores one complete local state per rank.  Rank 0 is not
    allowed to stand in for another rank.
    """
    if local_state is None:
        return None
    # A snapshot loaded from a previous checkpoint already contains the
    # aggregate; do not try to gather it again as if it were a local state.
    if local_state.get("states_by_rank") is not None:
        return local_state
    from src.experiment.rng_protocol import aggregate_rank_states

    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return aggregate_rank_states([local_state])
    world_size = torch.distributed.get_world_size()
    if world_size <= 1:
        return aggregate_rank_states([local_state])
    gathered: list[dict[str, Any] | None] = [None] * world_size
    torch.distributed.all_gather_object(gathered, local_state)
    states = [item for item in gathered if item is not None]
    if len(states) != world_size:
        raise CheckpointIntegrityError(
            f"Expected {world_size} rank RNG protocol states, got {len(states)}."
        )
    return aggregate_rank_states(states)


def collect_rank_data_states(data: Any) -> list[dict[str, Any]]:
    """Collect per-rank data positions, never substituting rank-0 state."""
    state = capture_data_state(data)
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return [state]
    world_size = torch.distributed.get_world_size()
    if world_size <= 1:
        return [state]
    gathered: list[dict[str, Any] | None] = [None] * world_size
    torch.distributed.all_gather_object(gathered, state)
    return [item for item in gathered if item is not None]


def restore_rank_data_state(
    data: Any, data_states: list[dict[str, Any]], rank: int
) -> bool:
    if not isinstance(data_states, list) or not data_states:
        raise CheckpointIntegrityError("data_states must be a non-empty list.")
    if rank < 0 or rank >= len(data_states):
        raise ResumePolicyError(
            f"Checkpoint has {len(data_states)} rank-local data states; rank {rank} is unavailable."
        )
    return restore_data_state(data, data_states[rank], required=True)


def restore_rank_rng_state(rng_states: list[dict[str, Any]], rank: int) -> None:
    if not isinstance(rng_states, list) or not rng_states:
        raise CheckpointIntegrityError("rng_states must be a non-empty list.")
    if rank < 0 or rank >= len(rng_states):
        raise ResumePolicyError(
            f"Checkpoint has {len(rng_states)} rank-local RNG states; rank {rank} is unavailable."
        )
    restore_rng_state(rng_states[rank])


def capture_data_state(data: Any) -> dict[str, Any]:
    dataloader = getattr(data, "dataloader", None)
    dataloader_state = None
    if dataloader is not None and hasattr(dataloader, "state_dict"):
        try:
            dataloader_state = dataloader.state_dict()
        except Exception:
            dataloader_state = None
    iterator = getattr(data, "iterator", None)
    if iterator is not None and hasattr(iterator, "state_dict"):
        return {
            "supported": True,
            "reason": "",
            "state": iterator.state_dict(),
            "source": "iterator",
            "dataloader_state": dataloader_state,
        }
    if dataloader is None or not hasattr(dataloader, "state_dict"):
        return {
            "supported": False,
            "reason": "iterator and dataloader have no state_dict()",
            "state": None,
            "source": None,
            "dataloader_state": None,
        }
    try:
        return {
            "supported": True,
            "reason": "",
            "state": dataloader.state_dict(),
            "source": "dataloader",
            "dataloader_state": dataloader_state,
        }
    except Exception as exc:  # pragma: no cover - defensive runtime branch
        return {
            "supported": False,
            "reason": repr(exc),
            "state": None,
            "source": None,
            "dataloader_state": None,
        }


def restore_data_state(data: Any, state: dict[str, Any], *, required: bool) -> bool:
    if not isinstance(state, dict) or not state.get("supported", False):
        if required:
            reason = "" if not isinstance(state, dict) else state.get("reason", "")
            raise UnsupportedStateError(
                f"Strict data-state restore is required but unavailable: {reason}"
            )
        return False
    source = state.get("source")
    if source == "iterator":
        iterator = getattr(data, "iterator", None)
        if iterator is None or not hasattr(iterator, "load_state_dict"):
            if required:
                raise UnsupportedStateError(
                    "data.iterator does not implement load_state_dict()."
                )
            return False
        try:
            iterator.load_state_dict(state["state"])
        except Exception as exc:
            if required:
                raise UnsupportedStateError(
                    f"Data state cannot be restored strictly: {exc}"
                ) from exc
            return False
    else:
        dataloader = getattr(data, "dataloader", None)
        if dataloader is None or not hasattr(dataloader, "load_state_dict"):
            if required:
                raise UnsupportedStateError("dataloader does not implement load_state_dict().")
            return False
        dataloader.load_state_dict(state["state"])

    dataloader_state = state.get("dataloader_state")
    if dataloader_state is not None:
        dataloader = getattr(data, "dataloader", None)
        if dataloader is not None and hasattr(dataloader, "load_state_dict"):
            dataloader.load_state_dict(dataloader_state)
    return True


def optimizer_signature(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    # `lr` and `initial_lr` are scheduler-controlled and may legitimately
    # differ between a fresh optimizer and the source checkpoint before the
    # scheduler state is loaded.  They are validated through scheduler restore.
    groups = []
    for group in optimizer.param_groups:
        groups.append(
            {
                key: value
                for key, value in group.items()
                if key not in ("params", "lr", "initial_lr")
            }
        )
    return {
        "type": type(optimizer).__name__,
        "group_count": len(optimizer.param_groups),
        "groups": groups,
        "parameter_shapes": [
            [list(parameter.shape) for parameter in group["params"]]
            for group in optimizer.param_groups
        ],
    }


def validate_optimizer_signature(
    optimizer: torch.optim.Optimizer, expected: dict[str, Any]
) -> None:
    actual = optimizer_signature(optimizer)
    if actual["type"] != expected.get("type"):
        raise ResumePolicyError(
            f"Optimizer type mismatch: expected {expected.get('type')}, got {actual['type']}."
        )
    if actual["group_count"] != expected.get("group_count"):
        raise ResumePolicyError(
            "Optimizer parameter-group count mismatch: "
            f"expected {expected.get('group_count')}, got {actual['group_count']}."
        )
    if actual["groups"] != expected.get("groups"):
        raise ResumePolicyError("Optimizer parameter-group configuration mismatch.")
    if actual["parameter_shapes"] != expected.get("parameter_shapes"):
        raise ResumePolicyError("Optimizer parameter shapes/order mismatch.")


def reset_adam_state(optimizer: torch.optim.Optimizer) -> None:
    """Reset all Adam/AdamW per-parameter history while preserving groups."""
    if not isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        raise UnsupportedStateError(
            "I1 reset_adam only supports torch.optim.Adam/AdamW; "
            f"got {type(optimizer).__name__}."
        )
    optimizer.state.clear()
    if optimizer.state:
        raise ResumePolicyError("Failed to clear optimizer.state completely.")
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            if parameter in optimizer.state:
                raise ResumePolicyError(
                    "Adam history remains for a parameter after reset_adam."
                )


def load_optimizer_state(
    optimizer: torch.optim.Optimizer,
    state_dict: dict[str, Any],
    *,
    policy: OptimizerStatePolicy,
) -> None:
    if policy not in ("restore", "reset_adam"):
        raise ResumePolicyError(f"Unknown optimizer_state_policy: {policy!r}.")
    if policy == "reset_adam" and not isinstance(
        optimizer, (torch.optim.Adam, torch.optim.AdamW)
    ):
        raise UnsupportedStateError(
            "I1 reset_adam only supports torch.optim.Adam/AdamW; "
            f"got {type(optimizer).__name__}."
        )
    optimizer.load_state_dict(state_dict)
    if policy == "reset_adam":
        reset_adam_state(optimizer)


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_manifest_path(checkpoint_path: str) -> str:
    return f"{checkpoint_path}{CHECKPOINT_MANIFEST_SUFFIX}"


def write_checkpoint_file(
    checkpoint_path: str,
    snapshot: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Atomically save a checkpoint and its sidecar SHA256 manifest."""
    parent = os.path.dirname(os.path.abspath(checkpoint_path))
    os.makedirs(parent, exist_ok=True)
    # Unique temporary path: a killed/full-disk save must not leave a
    # half-written file that a later save reuses or that is mistaken for a
    # valid checkpoint.
    temp_path = f"{checkpoint_path}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        torch.save(snapshot, temp_path)
        os.replace(temp_path, checkpoint_path)
    except BaseException:
        try:
            if os.path.isfile(temp_path):
                os.remove(temp_path)
        finally:
            raise

    sha256 = _sha256_file(checkpoint_path)
    manifest = {
        **metadata,
        "schema_version": metadata.get("schema_version", CHECKPOINT_SCHEMA_VERSION),
        "checkpoint_id": metadata.get("checkpoint_id", os.path.basename(checkpoint_path)),
        "checkpoint_sha256": sha256,
    }
    manifest_temp = f"{checkpoint_manifest_path(checkpoint_path)}.tmp"
    with open(manifest_temp, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True, default=str)
    os.replace(manifest_temp, checkpoint_manifest_path(checkpoint_path))
    return manifest


def read_checkpoint_file(
    checkpoint_path: str,
    *,
    require_manifest: bool,
    verify_hash: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Load a checkpoint and verify its sidecar manifest when required."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        snapshot = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CheckpointIntegrityError(f"Cannot load checkpoint: {exc}") from exc
    if not isinstance(snapshot, dict):
        raise CheckpointIntegrityError("Checkpoint payload must be a dict.")

    manifest_path = checkpoint_manifest_path(checkpoint_path)
    if not os.path.isfile(manifest_path):
        if require_manifest:
            raise CheckpointIntegrityError(
                f"Checkpoint manifest is required but missing: {manifest_path}"
            )
        return snapshot, None

    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise CheckpointIntegrityError(
            f"Unsupported checkpoint schema: {manifest.get('schema_version')!r}."
        )
    if verify_hash:
        actual = _sha256_file(checkpoint_path)
        expected = manifest.get("checkpoint_sha256")
        if not expected or actual != expected:
            raise CheckpointIntegrityError(
                "Checkpoint SHA256 does not match its manifest."
            )
    return snapshot, manifest


def stable_config_hash(config: Any) -> str:
    if hasattr(config, "to_dict"):
        config = config.to_dict()
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _state_equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (
            isinstance(left, torch.Tensor)
            and isinstance(right, torch.Tensor)
            and left.shape == right.shape
            and torch.equal(left, right)
        )
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (
            isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and np.array_equal(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(
            _state_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _state_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def non_adam_state_signature(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Return the branch-relevant state that must match between I1 and I2."""
    optimizer = snapshot.get("optimizer") or {}
    return {
        "net": snapshot.get("net"),
        "ema": snapshot.get("ema"),
        "lr_scheduler": snapshot.get("lr_scheduler"),
        "grad_scaler": snapshot.get("grad_scaler"),
        "stats": snapshot.get("stats"),
        "data_state": snapshot.get("data_state"),
        "data_states": snapshot.get("data_states"),
        "rng_states": snapshot.get("rng_states"),
        "optimizer_param_groups": optimizer.get("param_groups"),
    }


def non_adam_state_diff(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    left_signature = non_adam_state_signature(left)
    right_signature = non_adam_state_signature(right)
    keys = set(left_signature) | set(right_signature)
    return [
        key
        for key in sorted(keys)
        if not _state_equal(left_signature.get(key), right_signature.get(key))
    ]


def assert_non_adam_state_equal(
    left: dict[str, Any], right: dict[str, Any]
) -> None:
    differences = non_adam_state_diff(left, right)
    if differences:
        raise ResumePolicyError(
            "I1/I2 non-Adam state differs; the two branches are not comparable. "
            f"Different fields: {differences}."
        )


def write_json_temp(path: str, payload: dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=parent, delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        temp_path = handle.name
    os.replace(temp_path, path)
