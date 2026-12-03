"""The frozen 53-unique-configuration BGC experiment index.

The structure is frozen by the research plan:

    1 C0 + 4 U + 16 I0 + 16 I1 + 16 I2 = 53 unique configurations.

The four delta values are *candidate* values, not yet frozen.  Therefore the
matrix constructor requires the caller to pass an explicit ``delta_values``
sequence and records that the values are candidates.  This module does not
choose or freeze numeric research parameters.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Iterable, Sequence

MATRIX_VERSION = "bgc-53-config-v1"

# From the research plan: four candidate delta values, NOT yet frozen.
CANDIDATE_DELTA_VALUES: tuple[float, ...] = (0.05, 0.1, 0.2, 0.5)

PROTECTION_MECHANISMS: tuple[str, ...] = (
    "lb_clip",
    "progress_guard_qp_020",
    "progress_guard_qp_050",
    "gate_070",
)


class MatrixError(RuntimeError):
    pass


class ConfigPath(str, Enum):
    C0 = "C0"
    U = "U"
    I0 = "I0"
    I1 = "I1"
    I2 = "I2"


@dataclass(frozen=True)
class ExperimentConfig:
    config_id: str
    category: ConfigPath
    seed: int
    delta: float | None = None
    protection: str | None = None
    source_checkpoint_config_id: str | None = None
    budget: dict[str, int] | None = None
    rng_protocol_version: str = "bgc-rng-protocol-v1"
    matrix_version: str = MATRIX_VERSION
    pending_parameters: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["category"] = self.category.value
        payload["config_hash"] = self.config_hash()
        return payload

    def config_hash(self) -> str:
        payload = {
            "matrix_version": self.matrix_version,
            "config_id": self.config_id,
            "category": self.category.value,
            "seed": self.seed,
            "delta": self.delta,
            "protection": self.protection,
            "source_checkpoint_config_id": self.source_checkpoint_config_id,
            "budget": self.budget,
            "rng_protocol_version": self.rng_protocol_version,
            "pending_parameters": list(self.pending_parameters),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()


def _delta_tag(delta: float) -> str:
    return format(float(delta), ".10g")


def build_53_config_matrix(
    delta_values: Sequence[float] | None = None,
    *,
    seed: int = 0,
    n_pilot: int | None = None,
    n_pre: int | None = None,
    n_main: int | None = None,
    n_post: int | None = None,
) -> list[ExperimentConfig]:
    if delta_values is None:
        # Candidate values only; the caller must still acknowledge the pending
        # status in the returned configs.
        delta_values = CANDIDATE_DELTA_VALUES
    delta_values = tuple(float(value) for value in delta_values)
    if len(delta_values) != 4 or len(set(delta_values)) != 4:
        raise MatrixError("The frozen matrix requires exactly four distinct delta values.")
    if any(delta <= 0 for delta in delta_values):
        raise MatrixError("Delta values must be positive.")

    supplied_budget = (n_pilot, n_pre, n_main, n_post)
    if all(value is None for value in supplied_budget):
        budget = None
    elif any(value is None for value in supplied_budget):
        raise MatrixError("All budget values must be supplied together.")
    else:
        from src.experiment.budget import BudgetError, validate_budget_relations

        try:
            validate_budget_relations(n_pilot, n_pre, n_main, n_post)
        except BudgetError as exc:
            raise MatrixError(str(exc)) from exc
        budget = {
            "n_pilot": int(n_pilot),
            "n_pre": int(n_pre),
            "n_main": int(n_main),
            "n_post": int(n_post),
        }

    pending = ("delta_values_candidate",)
    configs: list[ExperimentConfig] = [
        ExperimentConfig(
            config_id="C0",
            category=ConfigPath.C0,
            seed=seed,
            budget=budget,
            pending_parameters=pending,
        )
    ]
    for delta in delta_values:
        tag = _delta_tag(delta)
        unprotected_id = f"U-d{tag}"
        configs.append(
            ExperimentConfig(
                config_id=unprotected_id,
                category=ConfigPath.U,
                seed=seed,
                delta=delta,
                budget=budget,
                pending_parameters=pending,
            )
        )
        for protection in PROTECTION_MECHANISMS:
            configs.append(
                ExperimentConfig(
                    config_id=f"I0-d{tag}-{protection}",
                    category=ConfigPath.I0,
                    seed=seed,
                    delta=delta,
                    protection=protection,
                    budget=budget,
                    pending_parameters=pending,
                )
            )
            configs.append(
                ExperimentConfig(
                    config_id=f"I1-d{tag}-{protection}",
                    category=ConfigPath.I1,
                    seed=seed,
                    delta=delta,
                    protection=protection,
                    source_checkpoint_config_id=unprotected_id,
                    budget=budget,
                    pending_parameters=pending,
                )
            )
            configs.append(
                ExperimentConfig(
                    config_id=f"I2-d{tag}-{protection}",
                    category=ConfigPath.I2,
                    seed=seed,
                    delta=delta,
                    protection=protection,
                    source_checkpoint_config_id=unprotected_id,
                    budget=budget,
                    pending_parameters=pending,
                )
            )
    validate_config_matrix(configs)
    return configs


def validate_config_matrix(configs: Iterable[ExperimentConfig]) -> None:
    configs = list(configs)
    ids = [config.config_id for config in configs]
    if len(configs) != 53:
        raise MatrixError(f"Expected 53 unique configs, got {len(configs)}.")
    if len(ids) != len(set(ids)):
        raise MatrixError("Config IDs must be unique.")
    counts = {path.value: 0 for path in ConfigPath}
    for config in configs:
        counts[config.category.value] += 1
        if config.category in (ConfigPath.I1, ConfigPath.I2):
            if config.source_checkpoint_config_id is None:
                raise MatrixError(f"{config.config_id} must name an Unprotected source.")
            source = next(
                (
                    candidate
                    for candidate in configs
                    if candidate.config_id == config.source_checkpoint_config_id
                ),
                None,
            )
            if source is None or source.category != ConfigPath.U:
                raise MatrixError(
                    f"{config.config_id} source must be an Unprotected U config."
                )
            if source.delta != config.delta:
                raise MatrixError(f"{config.config_id} source delta mismatch.")
    expected = {"C0": 1, "U": 4, "I0": 16, "I1": 16, "I2": 16}
    if counts != expected:
        raise MatrixError(f"Config category counts {counts} != {expected}.")


def matrix_manifest(configs: Iterable[ExperimentConfig]) -> dict[str, Any]:
    configs = list(configs)
    validate_config_matrix(configs)
    return {
        "matrix_version": MATRIX_VERSION,
        "unique_config_count": len(configs),
        "category_counts": {
            path.value: sum(1 for config in configs if config.category == path)
            for path in ConfigPath
        },
        "delta_values_are_candidates": True,
        "configs": [config.to_dict() for config in configs],
    }
