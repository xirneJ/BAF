import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from src.training.gradient_compensation import GradientCompensationAccumulator

RANK_INPUTS = (
    (torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([2.0, 1.0]), torch.tensor([1.0, 0.5])),
    (torch.tensor([[1.0, 1.0], [1.0, -1.0]]), torch.tensor([0.0, 1.0]), torch.tensor([-0.5, 0.5])),
)
INITIAL_THETA = torch.tensor([0.3, -0.4])


def _losses(theta: torch.Tensor, x: torch.Tensor, velocity: torch.Tensor, target: torch.Tensor):
    prediction = x @ theta
    loss_direction = (prediction - velocity).square().mean()
    loss_interval = (2.0 * (velocity - target) * prediction).mean()
    return loss_direction, loss_interval


def _accumulated_grad(theta: torch.Tensor, batches, *, synchronize: bool):
    accumulator = GradientCompensationAccumulator([theta])
    for x, velocity, target in batches:
        loss_direction, loss_interval = _losses(theta, x, velocity, target)
        accumulator.accumulate(loss_direction, loss_interval, scale=1.0 / len(batches))
    stats = accumulator.finalize(
        mode="bgc",
        strategy="lower_bound",
        delta_d=0.01,
        delta_i=0.01,
        sync_distributed=synchronize,
    )
    return theta.grad.detach().clone(), stats


def _ddp_worker(rank: int, port: int):
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        local_theta = INITIAL_THETA.clone().requires_grad_(True)
        local_grad, local_stats = _accumulated_grad(
            local_theta, [RANK_INPUTS[rank]], synchronize=True
        )

        global_theta = INITIAL_THETA.clone().requires_grad_(True)
        global_grad, global_stats = _accumulated_grad(
            global_theta, list(RANK_INPUTS), synchronize=False
        )


        torch.testing.assert_close(local_grad, global_grad, rtol=1e-7, atol=1e-9)
        torch.testing.assert_close(
            local_stats.lambda_direction, global_stats.lambda_direction, rtol=1e-7, atol=1e-9
        )
        torch.testing.assert_close(
            local_stats.lambda_interval, global_stats.lambda_interval, rtol=1e-7, atol=1e-9
        )
    finally:
        dist.destroy_process_group()


def test_two_rank_allreduce_computes_global_lambdas_before_combining():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_ddp_worker, args=(port,), nprocs=2, join=True)
