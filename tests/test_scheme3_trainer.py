import torch

from src.experiment.scheme3.checkpoint import (
    attach_scheme3_metadata,
    read_scheme3_metadata,
    validate_scheme3_metadata,
)
from src.experiment.scheme3.entry import build_run_plan
from src.training.scheme3_trainer import (
    combine_scheme3_gradients,
    optimizer_step_from_total,
)


def _metadata():
    return build_run_plan(
        "I1-T1g-V1a",
        layer_names=["w"],
        layer_sizes=[2],
        init_checkpoint_path="snapshots/alphaflow-B-2-finetune-init.pt",
        init_checkpoint_sha256="a" * 64,
        init_checkpoint_cfg_hash="b" * 64,
        init_model_state={"w": torch.zeros(2)},
    ).metadata


def test_combine_gradients_zero_compensation_equals_original():
    gd = [torch.tensor([1.0, 2.0])]
    gi = [torch.tensor([3.0, 4.0])]
    aux = [torch.tensor([0.5, -0.5])]
    features = [torch.zeros(2, 2)]
    result = combine_scheme3_gradients(
        gd, gi, aux, features, compensation=lambda x: [torch.zeros(2)]
    )
    assert result.finite
    assert not result.compensation.applied
    assert torch.equal(result.total[0], torch.tensor([4.5, 5.5]))


def test_combine_gradients_fixed_norm_and_step():
    gd = [torch.tensor([1.0, 0.0])]
    gi = [torch.tensor([0.0, 1.0])]
    aux = [torch.zeros(2)]
    features = [torch.ones(2, 2)]
    result = combine_scheme3_gradients(
        gd, gi, aux, features, compensation=lambda x: [torch.tensor([1.0, 1.0])]
    )
    assert result.compensation.applied
    assert torch.allclose(
        torch.linalg.vector_norm(torch.cat(result.delta)),
        0.1 * torch.linalg.vector_norm(torch.tensor([1.0, 1.0])),
    )
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    optimizer_step_from_total(optimizer, [parameter], result.total)
    assert torch.allclose(parameter, -0.1 * result.total[0].to(parameter.dtype))


def test_checkpoint_metadata_roundtrip_and_mismatch():
    metadata = _metadata()
    snapshot = attach_scheme3_metadata({"net": {}}, metadata)
    assert read_scheme3_metadata(snapshot)["config_id"] == metadata.config_id
    validate_scheme3_metadata(
        snapshot,
        expected_config_id=metadata.config_id,
        expected_init_seed=metadata.init_seed,
        expected_init_model_hash=metadata.init_model_state_hash,
    )
    try:
        validate_scheme3_metadata(
            snapshot,
            expected_config_id="wrong",
            expected_init_seed=metadata.init_seed,
            expected_init_model_hash=metadata.init_model_state_hash,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("metadata mismatch was not rejected")
