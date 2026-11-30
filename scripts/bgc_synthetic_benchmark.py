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

from src.training.gradient_compensation import (
    AdamUpdateMonitor,
    GradientCompensationAccumulator,
)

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
    update_monitor = AdamUpdateMonitor()
    history = []
    lambda_direction_values = []
    lambda_interval_values = []
    combined_norm_values = []
    feasible_values = []

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss_direction, loss_interval = objective_values(parameter)

        if mode == "original_total":
            direction_grad = torch.autograd.grad(
                loss_direction, [parameter], retain_graph=True, create_graph=False
            )[0]
            interval_grad = torch.autograd.grad(
                loss_interval, [parameter], create_graph=False
            )[0]
            parameter.grad = direction_grad + interval_grad
            snapshot = [parameter.detach().clone()]
            optimizer.step()
            projections = {
                "gd_dot_delta_theta": torch.dot(direction_grad, parameter.detach() - snapshot[0]),
                "gi_dot_delta_theta": torch.dot(interval_grad, parameter.detach() - snapshot[0]),
            }
        else:
            accumulator = GradientCompensationAccumulator([parameter])
            accumulator.accumulate(loss_direction, loss_interval)
            strategy = "midpoint" if mode == "bgc_midpoint" else "lower_bound"
            stats = accumulator.finalize(
                mode="joint" if mode == "joint" else "bgc",
                strategy=strategy,
                delta_d=0.1,
                delta_i=0.1,
            )
            snapshot = accumulator.snapshot_parameters()
            optimizer.step()
            projections = accumulator.compute_update_projections(snapshot)
            lambda_direction_values.append(float(stats.lambda_direction))
            lambda_interval_values.append(float(stats.lambda_interval))
            feasible_values.append(float(stats.coefficients_feasible))
            combined_norm_values.append(float(torch.linalg.vector_norm(parameter.detach() - snapshot[0])))

        update_monitor.update(projections)
        if step % 20 == 0 or step == steps - 1:
            history.append({"step": step + 1, **scalar_metrics(parameter, loss_direction, loss_interval)})

    final_direction, final_interval = objective_values(parameter)
    summary = {
        "mean_lambda_d": sum(lambda_direction_values) / len(lambda_direction_values) if lambda_direction_values else 0.0,
        "max_lambda_d": max(lambda_direction_values) if lambda_direction_values else 0.0,
        "mean_lambda_i": sum(lambda_interval_values) / len(lambda_interval_values) if lambda_interval_values else 0.0,
        "max_lambda_i": max(lambda_interval_values) if lambda_interval_values else 0.0,
        "feasible_fraction": sum(feasible_values) / len(feasible_values) if feasible_values else 1.0,
        "mean_parameter_update_norm": sum(combined_norm_values) / len(combined_norm_values) if combined_norm_values else 0.0,
        "both_negative_rate": update_monitor.both_negative_updates / update_monitor.monitored_updates,
        "monitored_updates": update_monitor.monitored_updates,
    }
    return {
        "mode": mode,
        "steps": steps,
        "lr": lr,
        "final": scalar_metrics(parameter, final_direction, final_interval),
        "summary": summary,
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

    modes = ["original_total", "joint", "bgc_midpoint", "bgc_lower_bound"]
    results = [run_mode(mode, args.steps, args.lr) for mode in modes]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(
        f"{'mode':>16} {'L_D':>12} {'L_I':>12} {'cos':>10} "
        f"{'mean_ld':>10} {'mean_li':>10} {'both<0':>9} {'feasible':>9}"
    )
    for result in results:
        final = result["final"]
        summary = result["summary"]
        print(
            f"{result['mode']:>16} {final['loss_direction']:12.6f} {final['loss_interval']:12.6f} "
            f"{final['gradient_cosine']:10.6f} {summary['mean_lambda_d']:10.4f} "
            f"{summary['mean_lambda_i']:10.4f} {summary['both_negative_rate']:9.3f} "
            f"{summary['feasible_fraction']:9.3f}"
        )
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
