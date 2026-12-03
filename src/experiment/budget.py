"""Successful-update budget and attempt state machine for BGC P0-C.

Budget is counted in successful generative optimizer updates.  Attempts,
skips, partial updates, unknown outcomes, phi updates, counterfactual Adam
updates, and microbatches are recorded separately and never counted as a
successful update.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

BUDGET_VERSION = "bgc-budget-v1"


class UpdateStatus(str, Enum):
    SUCCESS = "success"
    SKIP = "skip"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


class BudgetError(RuntimeError):
    pass


@dataclass
class BudgetState:
    version: str = BUDGET_VERSION
    attempts: int = 0
    successful_updates: int = 0
    skipped_updates: int = 0
    partial_updates: int = 0
    unknown_updates: int = 0
    ema_updates: int = 0
    optimizer_steps: int = 0
    next_attempt_id: int = 0
    # attempt_id -> recorded status; kept so a resumed run cannot double count.
    recorded_attempts: dict[int, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BudgetState":
        if data.get("version") != BUDGET_VERSION:
            raise BudgetError(
                f"Unsupported budget version: {data.get('version')!r}."
            )
        return cls(**data)


def classify_update_status(
    *,
    optimizer_stepped: bool,
    gradients_finite: bool = True,
    bgc_stats: Any = None,
) -> UpdateStatus:
    """Classify an actual training attempt from execution results.

    ``optimizer_stepped`` must be derived from the real optimizer/GradScaler
    path, not from log text.  BGC status is used only when the optimizer path
    itself executed.
    """
    if not optimizer_stepped:
        return UpdateStatus.SKIP
    if not gradients_finite:
        return UpdateStatus.SKIP
    if bgc_stats is not None:
        if bool(getattr(bgc_stats, "nonfinite", False)):
            return UpdateStatus.UNKNOWN
        if bool(getattr(bgc_stats, "update_skipped", False)):
            return UpdateStatus.SKIP
        if bool(getattr(bgc_stats, "compensation_infeasible", False)):
            return UpdateStatus.PARTIAL
    return UpdateStatus.SUCCESS


class BudgetTracker:
    def __init__(self, state: BudgetState | None = None):
        self.state = state if state is not None else BudgetState()
        if self.state.version != BUDGET_VERSION:
            raise BudgetError(f"Unsupported budget version: {self.state.version!r}.")

    def begin_attempt(self) -> int:
        attempt_id = self.state.next_attempt_id
        self.state.next_attempt_id += 1
        self.state.attempts += 1
        return attempt_id

    def record_attempt(
        self,
        attempt_id: int,
        status: UpdateStatus | str,
        *,
        ema_updated: bool = False,
        optimizer_step: bool = False,
    ) -> None:
        status = UpdateStatus(status)
        if attempt_id in self.state.recorded_attempts:
            prior = self.state.recorded_attempts[attempt_id]
            raise BudgetError(
                f"Attempt {attempt_id} was already recorded as {prior!r}; "
                "refusing to count it twice."
            )
        if status == UpdateStatus.SUCCESS:
            self.state.successful_updates += 1
        elif status == UpdateStatus.SKIP:
            self.state.skipped_updates += 1
        elif status == UpdateStatus.PARTIAL:
            self.state.partial_updates += 1
        else:
            self.state.unknown_updates += 1
        if ema_updated:
            self.state.ema_updates += 1
        if optimizer_step:
            self.state.optimizer_steps += 1
        self.state.recorded_attempts[attempt_id] = status.value

    def can_continue(self, budget: int) -> bool:
        if budget < 0:
            raise BudgetError("Budget must be non-negative.")
        return self.state.successful_updates < budget

    def remaining(self, budget: int) -> int:
        return max(0, int(budget) - self.state.successful_updates)

    def state_dict(self) -> dict[str, Any]:
        return self.state.to_dict()

    def load_state_dict(self, data: dict[str, Any]) -> None:
        self.state = BudgetState.from_dict(data)


def validate_budget_relations(n_pilot: int, n_pre: int, n_main: int, n_post: int) -> None:
    if min(n_pilot, n_pre, n_main, n_post) < 0:
        raise BudgetError("Budget values must be non-negative.")
    if not (n_pilot <= n_pre < n_main):
        raise BudgetError("Require N_pilot <= N_pre < N_main.")
    if n_main != n_pre + n_post:
        raise BudgetError("Require N_main = N_pre + N_post.")
