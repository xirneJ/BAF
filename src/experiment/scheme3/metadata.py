"""Scheme-3 checkpoint metadata and deterministic state hashing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

import torch

SCHEME3_METADATA_VERSION = "scheme3-checkpoint-metadata-v1"


def state_dict_hash(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Deterministic hash over names, dtypes, shapes and values."""
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = torch.as_tensor(state_dict[name]).detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class Scheme3CheckpointMetadata:
    config_id: str
    input_mode: str
    objective: str
    variant: str
    init_seed: int
    training_seed: int
    init_checkpoint_path: str
    init_checkpoint_sha256: str
    init_checkpoint_cfg_hash: str
    init_model_state_hash: str
    compensation_initial_state_hash: str
    countsketch_mapping_hashes: dict[str, str]
    registry_version: str = "scheme3-p1-config-v1"
    metadata_version: str = SCHEME3_METADATA_VERSION
    pending_parameters: tuple[str, ...] = field(default_factory=tuple)

    def validate(self) -> None:
        required = (
            self.config_id,
            self.init_checkpoint_path,
            self.init_checkpoint_sha256,
            self.init_checkpoint_cfg_hash,
            self.init_model_state_hash,
            self.compensation_initial_state_hash,
        )
        if any(not str(x) for x in required):
            raise ValueError("Scheme-3 checkpoint metadata has an empty required field.")
        if self.training_seed != 0:
            raise ValueError("Scheme-3 training_seed must be 0.")
        if self.init_seed <= 0:
            raise ValueError("Scheme-3 init_seed must be positive.")
        if self.variant == "V1-b" and not self.countsketch_mapping_hashes:
            raise ValueError("V1-b metadata requires CountSketch mapping hashes.")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["pending_parameters"] = list(self.pending_parameters)
        return payload

    def metadata_hash(self) -> str:
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


def build_scheme3_checkpoint_metadata(
    *,
    config_id: str,
    input_mode: str,
    objective: str,
    variant: str,
    init_seed: int,
    training_seed: int,
    init_checkpoint_path: str,
    init_checkpoint_sha256: str,
    init_checkpoint_cfg_hash: str,
    init_model_state_hash: str,
    compensation_initial_state_hash: str,
    countsketch_mapping_hashes: Mapping[str, str] | None = None,
    pending_parameters: tuple[str, ...] = (),
) -> Scheme3CheckpointMetadata:
    metadata = Scheme3CheckpointMetadata(
        config_id=str(config_id),
        input_mode=str(input_mode),
        objective=str(objective),
        variant=str(variant),
        init_seed=int(init_seed),
        training_seed=int(training_seed),
        init_checkpoint_path=str(init_checkpoint_path),
        init_checkpoint_sha256=str(init_checkpoint_sha256),
        init_checkpoint_cfg_hash=str(init_checkpoint_cfg_hash),
        init_model_state_hash=str(init_model_state_hash),
        compensation_initial_state_hash=str(compensation_initial_state_hash),
        countsketch_mapping_hashes=dict(countsketch_mapping_hashes or {}),
        pending_parameters=tuple(pending_parameters),
    )
    metadata.validate()
    return metadata
