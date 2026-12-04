"""Scheme-3 P1 run-plan assembly.

This module is deliberately a *planning/validation* entry: it builds the
per-config compensation modules and checkpoint metadata, and refuses to run
real training until the AlphaFlow training-loop integration is supplied.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

from src.experiment.scheme3_p1 import Scheme3P1Config, get_config
from src.experiment.scheme3.compensation import build_compensation
from src.experiment.scheme3.metadata import (
    Scheme3CheckpointMetadata,
    build_scheme3_checkpoint_metadata,
    state_dict_hash,
)

INPUT_DIM = {"I1": 2, "I4": 5}


@dataclass
class Scheme3P1RunPlan:
    config: Scheme3P1Config
    compensation: torch.nn.Module
    metadata: Scheme3CheckpointMetadata

    def validate(self) -> None:
        if self.config.input_mode not in INPUT_DIM:
            raise ValueError("Unknown scheme3 input mode.")
        self.metadata.validate()
        if self.metadata.config_id != self.config.config_id:
            raise ValueError("Run plan config_id/metadata mismatch.")


def build_run_plan(
    config_id: str,
    *,
    layer_names: Sequence[str],
    layer_sizes: Sequence[int],
    init_checkpoint_path: str,
    init_checkpoint_sha256: str,
    init_checkpoint_cfg_hash: str,
    init_model_state: Mapping[str, torch.Tensor],
    pending_parameters: tuple[str, ...] = (),
) -> Scheme3P1RunPlan:
    config = get_config(config_id)
    compensation, comp_meta = build_compensation(
        config.variant,
        in_dim=INPUT_DIM[config.input_mode],
        layer_names=layer_names,
        layer_sizes=layer_sizes,
        init_seed=config.init_seed,
    )
    metadata = build_scheme3_checkpoint_metadata(
        config_id=config.config_id,
        input_mode=config.input_mode,
        objective=config.objective,
        variant=config.variant,
        init_seed=config.init_seed,
        training_seed=config.training_seed,
        init_checkpoint_path=init_checkpoint_path,
        init_checkpoint_sha256=init_checkpoint_sha256,
        init_checkpoint_cfg_hash=init_checkpoint_cfg_hash,
        init_model_state_hash=state_dict_hash(init_model_state),
        compensation_initial_state_hash=str(comp_meta["initial_state_hash"]),
        countsketch_mapping_hashes=comp_meta["countsketch_mapping_hashes"],  # type: ignore[arg-type]
        pending_parameters=pending_parameters,
    )
    plan = Scheme3P1RunPlan(config=config, compensation=compensation, metadata=metadata)
    plan.validate()
    return plan


def list_run_plans(**kwargs) -> list[Scheme3P1RunPlan]:
    """Build all eight plans from the same initialization metadata."""
    from src.experiment.scheme3_p1 import list_configs

    return [build_run_plan(c.config_id, **kwargs) for c in list_configs()]
