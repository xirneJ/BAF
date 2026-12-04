import torch

from src.experiment.scheme3 import T2EMA
from src.training.scheme3_loop import Scheme3P1Trainer


def test_scheme3_loop_budget_skip_and_ema():
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    ema = T2EMA()
    ema.init_from_student([parameter])
    trainer = Scheme3P1Trainer(
        config_id="I1-T1g-V1a",
        parameters=[parameter],
        optimizer=optimizer,
        compensation=lambda features: [torch.ones(2)],
        n_main=2,
        t2_ema=ema,
    )
    gd = [torch.tensor([1.0, 0.0])]
    gi = [torch.tensor([0.0, 1.0])]
    aux = [torch.zeros(2)]
    features = [torch.ones(2, 2)]
    trainer.step(
        grads_d=gd,
        grads_i=gi,
        grads_aux=aux,
        features=features,
        update_status="skip",
    )
    assert trainer.state.successful_updates == 0
    assert trainer.state.skipped_updates == 1
    assert not trainer.done
    trainer.step(
        grads_d=gd,
        grads_i=gi,
        grads_aux=aux,
        features=features,
        update_status="success",
    )
    assert trainer.state.successful_updates == 1
    assert trainer.state.attempts == 2
    trainer.step(
        grads_d=gd,
        grads_i=gi,
        grads_aux=aux,
        features=features,
        update_status="success",
    )
    assert trainer.done
    assert trainer.state.t2_ema.updates == 2
