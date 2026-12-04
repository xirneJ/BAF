"""Attach and validate scheme-3 metadata inside a checkpoint dict."""

from __future__ import annotations

from typing import Any, Mapping

from src.experiment.scheme3.metadata import Scheme3CheckpointMetadata

SCHEME3_METADATA_KEY = "scheme3_metadata"


def attach_scheme3_metadata(
    snapshot: dict[str, Any],
    metadata: Scheme3CheckpointMetadata,
) -> dict[str, Any]:
    metadata.validate()
    snapshot[SCHEME3_METADATA_KEY] = metadata.to_dict()
    snapshot[SCHEME3_METADATA_KEY]["metadata_hash"] = metadata.metadata_hash()
    return snapshot


def read_scheme3_metadata(snapshot: Mapping[str, Any]) -> dict[str, Any] | None:
    value = snapshot.get(SCHEME3_METADATA_KEY)
    return dict(value) if isinstance(value, Mapping) else None


def validate_scheme3_metadata(
    snapshot: Mapping[str, Any],
    *,
    expected_config_id: str,
    expected_init_seed: int,
    expected_init_model_hash: str,
    expected_countsketch_hashes: Mapping[str, str] | None = None,
) -> None:
    payload = read_scheme3_metadata(snapshot)
    if payload is None:
        raise ValueError("Checkpoint is missing scheme3_metadata.")
    if str(payload.get("config_id")) != str(expected_config_id):
        raise ValueError("scheme3 config_id mismatch.")
    if int(payload.get("init_seed")) != int(expected_init_seed):
        raise ValueError("scheme3 init_seed mismatch.")
    if str(payload.get("init_model_state_hash")) != str(expected_init_model_hash):
        raise ValueError("scheme3 init_model_state_hash mismatch.")
    hashes = payload.get("countsketch_mapping_hashes") or {}
    if expected_countsketch_hashes is not None:
        if dict(hashes) != dict(expected_countsketch_hashes):
            raise ValueError("scheme3 CountSketch mapping hash mismatch.")
