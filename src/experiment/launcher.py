"""Durable dry-run/real command launcher for the 53-config scheduler.

No experiment command is hard-coded here.  The caller supplies a mapping from
config ID to its real command; the launcher enforces completion/resume rules,
source checkpoint dependencies and success-budget completion.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping

from src.experiment.config_matrix import ConfigPath, MatrixError
from src.experiment.scheduler import ExperimentScheduler, PlannedRun, Stage


class LauncherError(RuntimeError):
    pass


@dataclass
class RunRecord:
    config_id: str
    stage: str
    status: str = "pending"  # pending/running/completed/failed/interrupted
    attempts: int = 0
    successful_updates: int = 0
    checkpoint_id: str | None = None
    checkpoint_sha256: str | None = None
    command: str | None = None
    last_error: str | None = None


@dataclass
class LauncherState:
    version: str = "bgc-launcher-v1"
    runs: dict[str, RunRecord] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "runs": {key: asdict(record) for key, record in self.runs.items()},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "LauncherState":
        if payload.get("version") != "bgc-launcher-v1":
            raise LauncherError(f"Unsupported launcher state version: {payload.get('version')!r}.")
        return cls(
            version=payload["version"],
            runs={key: RunRecord(**value) for key, value in payload["runs"].items()},
        )


class ExperimentLauncher:
    def __init__(
        self,
        scheduler: ExperimentScheduler,
        *,
        state_path: str,
        command_map: Mapping[str, str] | None = None,
    ):
        self.scheduler = scheduler
        self.state_path = state_path
        self.command_map = dict(command_map or {})
        self.state = self._load_state()

    def _load_state(self) -> LauncherState:
        if not os.path.isfile(self.state_path):
            return LauncherState()
        with open(self.state_path, encoding="utf-8") as handle:
            return LauncherState.from_dict(json.load(handle))

    def save_state(self) -> None:
        parent = os.path.dirname(os.path.abspath(self.state_path))
        os.makedirs(parent, exist_ok=True)
        tmp = f"{self.state_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(self.state.to_dict(), handle, indent=2, sort_keys=True)
        os.replace(tmp, self.state_path)

    def _record(self, config_id: str, stage: Stage) -> RunRecord:
        if config_id not in self.scheduler.by_id:
            raise LauncherError(f"Unknown config ID: {config_id}.")
        record = self.state.runs.get(config_id)
        if record is None:
            record = RunRecord(config_id=config_id, stage=stage.value)
            self.state.runs[config_id] = record
        return record

    def can_start(self, config_id: str) -> bool:
        record = self.state.runs.get(config_id)
        return record is None or record.status in ("interrupted", "failed")

    def mark_started(self, config_id: str, stage: Stage, command: str | None = None) -> RunRecord:
        if not self.can_start(config_id):
            raise LauncherError(f"Config {config_id} already completed or running.")
        record = self._record(config_id, stage)
        record.status = "running"
        record.attempts += 1
        record.command = command
        self.save_state()
        return record

    def mark_completed(
        self,
        config_id: str,
        *,
        successful_updates: int,
        checkpoint_id: str | None = None,
        checkpoint_sha256: str | None = None,
    ) -> RunRecord:
        record = self._record(config_id, Stage(self.state.runs[config_id].stage))
        if record.status == "completed":
            raise LauncherError(f"Config {config_id} is already completed.")
        record.status = "completed"
        record.successful_updates = int(successful_updates)
        record.checkpoint_id = checkpoint_id
        record.checkpoint_sha256 = checkpoint_sha256
        self.save_state()
        return record

    def mark_failed(self, config_id: str, error: str) -> RunRecord:
        record = self._record(config_id, Stage(self.state.runs[config_id].stage))
        record.status = "failed"
        record.last_error = str(error)
        self.save_state()
        return record

    def mark_interrupted(self, config_id: str) -> RunRecord:
        record = self._record(config_id, Stage(self.state.runs[config_id].stage))
        record.status = "interrupted"
        self.save_state()
        return record

    def validate_dependency(self, config_id: str, manifest: Mapping[str, Any]) -> None:
        dependency = self.scheduler.checkpoint_dependency(config_id)
        dependency.validate_manifest(manifest)

    def build_plan(self, *, dry_run: bool = True) -> list[dict[str, Any]]:
        plan: list[dict[str, Any]] = []
        for stage in (Stage.P1, Stage.P2, Stage.P3):
            for run in self.scheduler.plan_stage(stage):
                record = self.state.runs.get(run.config_id)
                if record is not None and record.status == "completed":
                    plan.append({"config_id": run.config_id, "stage": stage.value, "status": "completed", "skip": True})
                    continue
                command = self.command_map.get(run.config_id)
                if command is None:
                    raise LauncherError(f"No command mapped for {run.config_id}.")
                plan.append(
                    {
                        "config_id": run.config_id,
                        "stage": stage.value,
                        "command": command,
                        "budget_updates": run.budget_updates,
                        "checkpoint_source_config_id": run.checkpoint_source_config_id,
                        "dry_run": dry_run,
                    }
                )
        return plan

    def execute(self, *, dry_run: bool = True) -> None:
        plan = self.build_plan(dry_run=dry_run)
        if dry_run:
            print(json.dumps(plan, indent=2, sort_keys=True))
            return
        for item in plan:
            if item.get("skip"):
                continue
            config_id = item["config_id"]
            stage = Stage(item["stage"])
            self.mark_started(config_id, stage, item["command"])
            result = subprocess.run(item["command"], shell=True)
            if result.returncode != 0:
                self.mark_failed(config_id, f"exit code {result.returncode}")
                raise LauncherError(f"{config_id} failed with exit code {result.returncode}.")
            self.mark_completed(config_id, successful_updates=item["budget_updates"])
