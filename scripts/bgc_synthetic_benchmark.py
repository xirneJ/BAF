"""Small deterministic smoke benchmark for the two-objective gradient combiner.

This is not an ImageNet experiment and does not claim FID improvements.  It
checks that the production combiner behaves sensibly on two conflicting
quadratic objectives and gives reproducible optimizer diagnostics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.gradient_compensation import GradientCompensationAccumulator

INITIAL_THETA = torch.tensor([0.0, 0.0], dtype=torch.float64)
DIRECTION_CENTER = torch.tensor([1.0, 0.0], dtype=torch.float64)
INTERVAL_CENTER = torch.tensor([-1.0, 1.0], dtype=torch.float64)
DIRECTION_HESSIAN = torch.tensor([4.0, 1.0], dtype=torch.float64)
INTERVAL_HESSIAN = torch.tensor([1.0, 4.0], dtype=torch.float64)


def objective_values(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    direction_delta = theta - DIRECTION_CENTER
    interval_delta = theta - INTERVAL_CENTER
    loss_direction = 0.5 * (DIRECTION_HESSIAN * direction_delta.square()).sum()
    loss_interval = 0.5 * (INTERVAL_HESSIAN * interval_delta.square()).sum()
    return loss_direction, loss_interval


def gradient_values(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    direction_grad = DIRECTION_HESSIAN * (theta - DIRECTION_CENTER)
    interval_grad = INTERVAL_HESSIAN * (theta - INTERVAL_CENTER)
    return direction_grad, interval_grad


def scalar_metrics(theta: torch.Tensor, loss_direction: torch.Tensor, loss_interval: torch.Tensor) -> dict[str, float]:
    grad_direction, grad_interval = gradient_values(theta)
    cosine = torch.nn.functional.cosine_similarity(grad_direction, grad_interval, dim=0)
    return {
        "loss_direction": float(loss_direction.detach()),
        "loss_interval": float(loss_interval.detach()),
        "gradient_cosine": float(cosine.detach()),
        "theta_0": float(theta[0].detach()),
        "theta_1": float(theta[1].detach()),
    }


def run_mode(mode: str, steps: int, lr: float) -> dict:
    parameter = nn.Parameter(INITIAL_THETA.clone())
    optimizer = torch.optim.Adam([parameter], lr=lr)
    history = []

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss_direction, loss_interval = objective_values(parameter)
        if mode == "original_total":
            (loss_direction + loss_interval).backward()
        else:
            accumulator = GradientCompensationAccumulator([parameter])
            accumulator.accumulate(loss_direction, loss_interval)
            accumulator.finalize(mode=mode)
        optimizer.step()
        if step % 20 == 0 or step == steps - 1:
            history.append({"step": step + 1, **scalar_metrics(parameter, loss_direction, loss_interval)})

    final_direction, final_interval = objective_values(parameter)
    return {
        "mode": mode,
        "steps": steps,
        "lr": lr,
        "final": scalar_metrics(parameter, final_direction, final_interval),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/bgc_synthetic/benchmark.json"),
    )
    args = parser.parse_args()

    modes = ["original_total", "direction", "interval", "joint", "bgc"]
    results = [run_mode(mode, args.steps, args.lr) for mode in modes]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"{'mode':>16} {'L_D':>12} {'L_I':>12} {'cos':>10} {'theta0':>10} {'theta1':>10}")
    for result in results:
        final = result["final"]
        print(
            f"{result['mode']:>16} {final['loss_direction']:12.6f} {final['loss_interval']:12.6f} "
            f"{final['gradient_cosine']:10.6f} {final['theta_0']:10.6f} {final['theta_1']:10.6f}"
        )
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
