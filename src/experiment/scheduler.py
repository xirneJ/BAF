"""Dry-run experiment scheduler for the frozen 53-config BGC matrix.

This module does not launch training.  It validates the matrix and produces
explicit P1/P2/P3/P4 plans with budget and checkpoint dependencies.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping

from src.experiment.budget import BudgetError, validate_budget_relations
from src.experiment.config_matrix import (
    ConfigPath,
    ExperimentConfig,
    MatrixError,
    build_53_config_matrix,
    validate_config_matrix,
)


class Stage(str, Enum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


@dataclass(frozen=True)
class BudgetPlan:
    n_pilot: int
    n_pre: int
    n_main: int
    n_post: int
    n_confirm: int

    def validate(self) -> None:
        validate_budget_relations(self.n_pilot, self.n_pre, self.n_main, self.n_post)
        if self.n_confirm <= 0:
            raise BudgetError("n_confirm must be positive.")


@dataclass(frozen=True)
class PlannedRun:
    stage: Stage
    config_id: str
    seed: int
    budget_updates: int
    checkpoint_source_config_id: str | None = None
    checkpoint_source_phase: str | None = None
    is_unique_config: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["stage"] = self.stage.value
        return payload


@dataclass(frozen=True)
class CheckpointDependency:
    source_config_id: str
    source_phase: str
    required_checkpoint_id: str | None
    required_checkpoint_sha256: str | None
    source_budget_updates: int

    def validate_manifest(self, manifest: Mapping[str, Any]) -> None:
        if self.required_checkpoint_id is not None:
            if manifest.get("checkpoint_id") != self.required_checkpoint_id:
                raise MatrixError(
                    "Checkpoint ID mismatch for P3 dependency: "
                    f"expected {self.required_checkpoint_id}, got {manifest.get('checkpoint_id')}."
                )
        if self.required_checkpoint_sha256 is not None:
            if manifest.get("checkpoint_sha256") != self.required_checkpoint_sha256:
                raise MatrixError("Checkpoint SHA256 mismatch for P3 dependency.")


class ExperimentScheduler:
    def __init__(
        self,
        configs: Iterable[ExperimentConfig] | None = None,
        *,
        budget: BudgetPlan | None = None,
        delta_values: Iterable[float] | None = None,
        seed: int = 0,
    ):
        if configs is None:
            if budget is None:
                configs = build_53_config_matrix(delta_values, seed=seed)
            else:
                configs = build_53_config_matrix(
                    delta_values,
                    seed=seed,
                    n_pilot=budget.n_pilot,
                    n_pre=budget.n_pre,
                    n_main=budget.n_main,
                    n_post=budget.n_post,
                )
        self.configs = list(configs)
        validate_config_matrix(self.configs)
        self.budget = budget
        if budget is not None:
            budget.validate()
        self.by_id = {config.config_id: config for config in self.configs}

    def _budget_for(self, stage: Stage, config: ExperimentConfig) -> int:
        if self.budget is None:
            raise MatrixError(
                "Scheduler budget values are not frozen/supplied; pass BudgetPlan."
            )
        if stage == Stage.P1:
            return self.budget.n_main
        if stage == Stage.P2:
            return self.budget.n_main
        if stage == Stage.P3:
            return self.budget.n_post
        return self.budget.n_confirm

    def plan_stage(self, stage: Stage) -> list[PlannedRun]:
        runs: list[PlannedRun] = []
        if stage == Stage.P1:
            for config in self.configs:
                if config.category in (ConfigPath.C0, ConfigPath.U):
                    runs.append(
                        PlannedRun(
                            stage=stage,
                            config_id=config.config_id,
                            seed=config.seed,
                            budget_updates=self._budget_for(stage, config),
                        )
                    )
        elif stage == Stage.P2:
            for config in self.configs:
                if config.category == ConfigPath.I0:
                    runs.append(
                        PlannedRun(
                            stage=stage,
                            config_id=config.config_id,
                            seed=config.seed,
                            budget_updates=self._budget_for(stage, config),
                        )
                    )
        elif stage == Stage.P3:
            for config in self.configs:
                if config.category in (ConfigPath.I1, ConfigPath.I2):
                    runs.append(
                        PlannedRun(
                            stage=stage,
                            config_id=config.config_id,
                            seed=config.seed,
                            budget_updates=self._budget_for(stage, config),
                            checkpoint_source_config_id=config.source_checkpoint_config_id,
                            checkpoint_source_phase="pre",
                        )
                    )
        else:
            raise MatrixError("P4 candidates must be supplied explicitly.")
        return runs

    def plan_all(self) -> dict[Stage, list[PlannedRun]]:
        return {
            Stage.P1: self.plan_stage(Stage.P1),
            Stage.P2: self.plan_stage(Stage.P2),
            Stage.P3: self.plan_stage(Stage.P3),
        }

    def construct_branch_pair(
        self,
        i1_config_id: str,
        i2_config_id: str,
        branch_loader: Any,
        **loader_kwargs: Any,
    ) -> Any:
        """Build the actual P3 I1/I2 pair through the supplied real loader.

        The scheduler validates that both IDs are I1/I2, share the same
        Unprotected source and delta, and have different optimizer policies.
        ``branch_loader`` is expected to be
        ``network_utils.load_i1_i2_branch_pair`` (or an equivalent real
        branch constructor), which performs the non-Adam comparison.
        """
        i1 = self.by_id[i1_config_id]
        i2 = self.by_id[i2_config_id]
        if i1.category != ConfigPath.I1 or i2.category != ConfigPath.I2:
            raise MatrixError("P3 branch pair must be one I1 and one I2 config.")
        if i1.source_checkpoint_config_id != i2.source_checkpoint_config_id:
            raise MatrixError("I1/I2 branch pair must share one Unprotected source.")
        if i1.delta != i2.delta:
            raise MatrixError("I1/I2 branch pair must share one delta.")
        if i1.seed != i2.seed:
            raise MatrixError("I1/I2 branch pair must share one seed.")
        return branch_loader(i1, i2, **loader_kwargs)

    def checkpoint_dependency(
        self,
        config_id: str,
        *,
        n_pre: int | None = None,
        required_checkpoint_id: str | None = None,
        required_checkpoint_sha256: str | None = None,
    ) -> CheckpointDependency:
        config = self.by_id[config_id]
        if config.category not in (ConfigPath.I1, ConfigPath.I2):
            raise MatrixError(f"{config_id} is not an I1/I2 staged config.")
        if config.source_checkpoint_config_id is None:
            raise MatrixError(f"{config_id} has no Unprotected source.")
        source = self.by_id[config.source_checkpoint_config_id]
        if source.category != ConfigPath.U:
            raise MatrixError("I1/I2 source must be an Unprotected config.")
        if source.delta != config.delta:
            raise MatrixError("I1/I2 source delta mismatch.")
        return CheckpointDependency(
            source_config_id=source.config_id,
            source_phase="pre",
            required_checkpoint_id=required_checkpoint_id,
            required_checkpoint_sha256=required_checkpoint_sha256,
            source_budget_updates=(
                self.budget.n_pre if self.budget is not None else 0
            ),
        )

    def plan_p4(self, candidate_config_ids: Iterable[str], *, seed: int) -> list[PlannedRun]:
        candidate_ids = list(dict.fromkeys(candidate_config_ids))
        if not candidate_ids:
            raise MatrixError("P4 requires at least one candidate.")
        runs = []
        for config_id in candidate_ids:
            if config_id not in self.by_id:
                raise MatrixError(f"Unknown P4 candidate: {config_id}.")
            runs.append(
                PlannedRun(
                    stage=Stage.P4,
                    config_id=config_id,
                    seed=int(seed),
                    budget_updates=self._budget_for(Stage.P4, self.by_id[config_id]),
                    is_unique_config=False,
                    metadata={"confirmation_run": True},
                )
            )
        return runs

    def dry_run(self) -> dict[str, Any]:
        plan = self.plan_all()
        return {
            "unique_config_count": len(self.configs),
            "stages": {
                stage.value: [run.to_dict() for run in runs]
                for stage, runs in plan.items()
            },
            "counts": {
                stage.value: len(runs) for stage, runs in plan.items()
            },
        }

    def to_json(self) -> str:
        return json.dumps(self.dry_run(), indent=2, sort_keys=True)


def select_p4_candidates(
    dev_results: Mapping[str, float],
    *,
    shortlist: Iterable[str] | None = None,
) -> list[str]:
    """Return an explicitly supplied shortlist; no automatic threshold exists."""
    if shortlist is None:
        raise MatrixError(
            "P4 candidate selection requires an explicit human shortlist; "
            "the frozen plan has no automatic Dev FID threshold."
        )
    selected = list(dict.fromkeys(shortlist))
    missing = [config_id for config_id in selected if config_id not in dev_results]
    if missing:
        raise MatrixError(f"Shortlist has no Dev result: {missing}.")
    return selected
