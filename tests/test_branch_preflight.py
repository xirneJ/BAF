import copy

import pytest
import torch

from src.training import resume_policy as rp
from src.training.branch_preflight import compare_branch_preflights


def _payload(seed=1, source_id="source.pt", source_sha="a" * 64):
    return {
        "rank": 0,
        "net": {"w": torch.full((2,), float(seed))},
        "ema": {"w": torch.full((2,), float(seed))},
        "lr_scheduler": {"last_epoch": 1},
        "grad_scaler": {"scale": 1.0},
        "stats": {"cur_step": 1, "successful_updates": 1},
        "data_state": {"supported": True, "state": {"position": 1}},
        "data_states": [{"supported": True, "state": {"position": 1}}],
        "rng_states": [rp.capture_rng_state()],
        "optimizer": {"type": "Adam", "param_groups": [{"lr": 0.1}]},
        "source_checkpoint_id": source_id,
        "source_checkpoint_sha256": source_sha,
    }


def test_branch_preflight_compares_only_non_adam_state(tmp_path):
    i1 = _payload()
    i1["stats"]["start_time"] = 1.0
    i2 = copy.deepcopy(i1)
    i2["stats"]["start_time"] = 2.0
    # Adam history is intentionally absent from this branch-start payload.
    p1 = tmp_path / "i1.pt"
    p2 = tmp_path / "i2.pt"
    torch.save(i1, p1)
    torch.save(i2, p2)
    compare_branch_preflights(str(p1), str(p2))

    tampered = copy.deepcopy(i2)
    tampered["net"]["w"] += 1
    p3 = tmp_path / "i2_bad.pt"
    torch.save(tampered, p3)
    with pytest.raises(rp.ResumePolicyError):
        compare_branch_preflights(str(p1), str(p3))


def test_branch_preflight_rejects_source_mismatch(tmp_path):
    p1 = tmp_path / "i1.pt"
    p2 = tmp_path / "i2.pt"
    torch.save(_payload(source_id="a.pt"), p1)
    torch.save(_payload(source_id="b.pt"), p2)
    with pytest.raises(rp.ResumePolicyError):
        compare_branch_preflights(str(p1), str(p2))
