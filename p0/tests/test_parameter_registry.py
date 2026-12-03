import copy
from types import SimpleNamespace

import torch
import torch.nn as nn

from src.training.parameter_registry import (
    build_parameter_registry,
    group_registry_by_layer,
    validate_registry,
)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.x_embedder = nn.Linear(4, 8)
        self.blocks = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
        self.final_layer = nn.Linear(8, 2)


class TiedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
        self.blocks[1].weight = self.blocks[0].weight


def test_registry_names_shapes_and_metadata():
    model = ToyModel()
    registry = build_parameter_registry(model, num_blocks=2)
    named = dict(model.named_parameters())
    assert len(registry) == len(named)
    assert [entry.name for entry in registry] == list(named)
    by_name = {entry.name: entry for entry in registry}
    emb = by_name["x_embedder.weight"]
    assert emb.layer_type == "patch_embed"
    assert emb.layer_index is None
    assert emb.depth_ratio == 0.0
    block0 = by_name["blocks.0.weight"]
    assert block0.layer_type == "block"
    assert block0.layer_index == 0
    assert block0.depth_ratio == 0.0
    block1 = by_name["blocks.1.weight"]
    assert block1.layer_index == 1
    assert block1.depth_ratio == 1.0
    final = by_name["final_layer.weight"]
    assert final.layer_type == "final_layer"


def test_registry_validation_and_param_group_mapping():
    model = ToyModel()
    optimizer = torch.optim.Adam(
        [
            {"params": list(model.x_embedder.parameters()) + list(model.blocks.parameters())},
            {"params": list(model.final_layer.parameters())},
        ]
    )
    registry = build_parameter_registry(model, optimizer=optimizer, num_blocks=2)
    result = validate_registry(registry, model)
    assert result["errors"] == []
    for entry in registry:
        expected = 0 if "final_layer" not in entry.name else 1
        assert entry.param_group == expected


def test_registry_building_does_not_mutate_model():
    model = ToyModel()
    state_before = copy.deepcopy(model.state_dict())
    registry = build_parameter_registry(model, num_blocks=2)
    assert len(registry) > 0
    state_after = model.state_dict()
    for key in state_before:
        assert torch.equal(state_before[key], state_after[key])


def test_group_registry_by_layer_has_prefix_groups():
    model = ToyModel()
    groups = group_registry_by_layer(build_parameter_registry(model, num_blocks=2))
    assert "x_embedder" in groups
    assert "blocks.0" in groups
    assert "final_layer" in groups


def test_shared_parameter_aliases_are_recorded():
    model = TiedModel()
    registry = build_parameter_registry(model, num_blocks=2)
    tied = [entry for entry in registry if "blocks.0.weight" in entry.aliases]
    assert len(tied) == 1
    assert "blocks.1.weight" in tied[0].aliases
    assert tied[0].name == "blocks.0.weight"


def test_num_blocks_inferred_from_model_cfg():
    model = ToyModel()
    model.cfg = SimpleNamespace(num_blocks=2)
    registry = build_parameter_registry(model)
    block1 = {entry.name: entry for entry in registry}["blocks.1.weight"]
    assert block1.depth_ratio == 1.0


def test_missing_num_blocks_raises_for_block_model():
    model = ToyModel()
    try:
        build_parameter_registry(model)
    except ValueError as exc:
        assert "num_blocks" in str(exc)
    else:
        raise AssertionError("expected ValueError when num_blocks cannot be inferred")
