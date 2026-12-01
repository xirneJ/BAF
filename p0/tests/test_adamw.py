import torch

from p0.adamw import init_state, manual_adamw_step


def _run_torch(params, grads_seq, *, lr, weight_decay, betas, eps, clip=None, lrs=None):
    refs = [torch.nn.Parameter(p.clone()) for p in params]
    opt = torch.optim.AdamW(
        refs,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        foreach=False,
        fused=False,
    )
    for t, grads in enumerate(grads_seq, start=1):
        if lrs is not None:
            opt.param_groups[0]["lr"] = lrs[t - 1]
        if isinstance(grads, torch.Tensor):
            grads = [grads]
        for p, g in zip(refs, grads):
            p.grad = g.clone()
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(refs, clip)
        opt.step()
    return refs, opt


def test_manual_adamw_matches_torch_single_param():
    torch.manual_seed(0)
    p0 = torch.randn(7, dtype=torch.float64)
    grads = [
        torch.randn(7, dtype=torch.float64) for _ in range(30)
    ]
    lr, wd, betas, eps, clip = 3e-4, 0.01, (0.9, 0.999), 1e-8, 0.5
    refs, opt = _run_torch(
        [p0], grads, lr=lr, weight_decay=wd, betas=betas, eps=eps, clip=clip
    )
    p = p0.clone()
    state = init_state([p])
    for t, g in enumerate(grads, start=1):
        (p,), state = manual_adamw_step(
            [p],
            [g],
            state,
            t,
            lrs=[lr],
            weight_decays=[wd],
            betas=betas,
            eps=eps,
            clip_max_norm=clip,
        )
    assert torch.allclose(p, refs[0].detach(), rtol=0, atol=1e-12)
    assert torch.allclose(
        state[0][0], opt.state[refs[0]]["exp_avg"], rtol=0, atol=1e-12
    )
    assert torch.allclose(
        state[0][1], opt.state[refs[0]]["exp_avg_sq"], rtol=0, atol=1e-12
    )


def test_manual_adamw_matches_torch_param_groups_and_schedule():
    torch.manual_seed(1)
    p0 = torch.randn(5, dtype=torch.float64)
    p1 = torch.randn(3, dtype=torch.float64)
    grads = [
        [torch.randn(5, dtype=torch.float64), torch.randn(3, dtype=torch.float64)]
        for _ in range(12)
    ]
    lrs = [1e-3 * (0.9 ** (t - 1)) for t in range(1, 13)]
    refs = [torch.nn.Parameter(p0.clone()), torch.nn.Parameter(p1.clone())]
    opt = torch.optim.AdamW(
        [
            {"params": [refs[0]], "lr": lrs[0], "weight_decay": 0.0},
            {"params": [refs[1]], "lr": lrs[0] * 0.1, "weight_decay": 0.05},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
        foreach=False,
        fused=False,
    )
    for t, gs in enumerate(grads):
        opt.param_groups[0]["lr"] = lrs[t]
        opt.param_groups[1]["lr"] = lrs[t] * 0.1
        for p, g in zip(refs, gs):
            p.grad = g.clone()
        opt.step()

    ours = [p0.clone(), p1.clone()]
    state = init_state(ours)
    for t, gs in enumerate(grads, start=1):
        lr = lrs[t - 1]
        ours, state = manual_adamw_step(
            ours,
            gs,
            state,
            t,
            lrs=[lr, lr * 0.1],
            weight_decays=[0.0, 0.05],
            betas=(0.9, 0.999),
            eps=1e-8,
        )
    for got, ref in zip(ours, refs):
        assert torch.allclose(got, ref.detach(), rtol=0, atol=1e-13)
