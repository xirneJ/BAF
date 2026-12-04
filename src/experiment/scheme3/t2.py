"""Scheme-3 T2-J2-A objective support and independent beta=0.999 EMA."""

from __future__ import annotations

from typing import Sequence

import torch

T2_BETA = 0.999
K_STUDENT = 1
K_TEACHER = 8
STUDENT_GRID = (1.0, 0.0)
TEACHER_GRID = (1.0, 7 / 8, 6 / 8, 5 / 8, 4 / 8, 3 / 8, 2 / 8, 1 / 8, 0.0)


def j2a_loss(
    student_x0: torch.Tensor,
    teacher_x0: torch.Tensor,
) -> torch.Tensor:
    """MSE to the stop-gradient teacher sample."""
    if student_x0.shape != teacher_x0.shape:
        raise ValueError("student/teacher sample shape mismatch.")
    return (student_x0 - teacher_x0.detach()).square().mean()


class T2EMA:
    """Independent EMA for T2 with beta=0.999, updated only on success."""

    def __init__(self, beta: float = T2_BETA) -> None:
        if float(beta) != T2_BETA:
            raise ValueError("T2 EMA beta is frozen at 0.999.")
        self.beta = float(beta)
        self._params: list[torch.Tensor] | None = None
        self.updates = 0

    def init_from_student(self, student: Sequence[torch.Tensor]) -> None:
        self._params = [torch.as_tensor(p).detach().clone() for p in student]
        self.updates = 0

    @property
    def initialized(self) -> bool:
        return self._params is not None

    def update(self, student: Sequence[torch.Tensor], *, success: bool) -> None:
        if not success:
            return
        if self._params is None:
            self.init_from_student(student)
            return
        if len(student) != len(self._params):
            raise ValueError("T2 EMA parameter count mismatch.")
        with torch.no_grad():
            for ema, param in zip(self._params, student):
                ema.mul_(self.beta).add_(torch.as_tensor(param).detach(), alpha=1.0 - self.beta)
        self.updates += 1

    def state_dict(self) -> dict[str, object]:
        return {
            "beta": self.beta,
            "updates": self.updates,
            "params": None if self._params is None else [p.clone() for p in self._params],
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if float(state["beta"]) != T2_BETA:
            raise ValueError("Checkpoint T2 EMA beta is not 0.999.")
        params = state["params"]
        if params is None:
            self._params = None
        else:
            self._params = [torch.as_tensor(p).detach().clone() for p in params]
        self.updates = int(state["updates"])
