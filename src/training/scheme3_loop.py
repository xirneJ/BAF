"""Minimal scheme-3 P1 update loop independent of the AlphaFlow model.

The loop consumes already-computed weighted gradients and features.  This keeps
the frozen math testable while the AlphaFlow training loop wiring remains a
separate integration step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch

from src.experiment.scheme3.t2 import T2EMA
from src.training.scheme3_trainer import (
    Scheme3GradientResult,
    combine_scheme3_gradients,
    optimizer_step_from_total,
)


@dataclass
class Scheme3P1LoopState:
    config_id: str
    n_main: int = 5000
    successful_updates: int = 0
    attempts: int = 0
    skipped_updates: int = 0
    t2_ema: T2EMA | None = None
    last: Scheme3GradientResult | None = None


class Scheme3P1Trainer:
    """Generic one-step scheme-3 loop; AlphaFlow supplies gradients/features."""

    def __init__(
        self,
        *,
        config_id: str,
        parameters: Sequence[torch.nn.Parameter],
        optimizer: torch.optim.Optimizer,
        compensation: Callable[[Sequence[torch.Tensor]], Sequence[torch.Tensor]],
        n_main: int = 5000,
        t2_ema: T2EMA | None = None,
    ) -> None:
        self.config_id = str(config_id)
        self.parameters = list(parameters)
        self.optimizer = optimizer
        self.compensation = compensation
        self.state = Scheme3P1LoopState(config_id=self.config_id, n_main=int(n_main))
        self.state.t2_ema = t2_ema

    def step(
        self,
        *,
        grads_d: Sequence[torch.Tensor],
        grads_i: Sequence[torch.Tensor],
        grads_aux: Sequence[torch.Tensor],
        features: Sequence[torch.Tensor],
        update_status: str = "success",
    ) -> Scheme3GradientResult:
        self.state.attempts += 1
        result = combine_scheme3_gradients(
            grads_d,
            grads_i,
            grads_aux,
            features,
            self.compensation,
        )
        self.state.last = result
        success = (
            update_status == "success"
            and result.finite
            and result.compensation.applied
        )
        if success:
            optimizer_step_from_total(self.optimizer, self.parameters, result.total)
            self.state.successful_updates += 1
            if self.state.t2_ema is not None and self.state.t2_ema.initialized:
                self.state.t2_ema.update(self.parameters, success=True)
        else:
            self.state.skipped_updates += 1
            if self.state.t2_ema is not None and self.state.t2_ema.initialized:
                self.state.t2_ema.update(self.parameters, success=False)
        return result

    @property
    def done(self) -> bool:
        return self.state.successful_updates >= self.state.n_main
