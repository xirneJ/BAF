"""Parameter/module registry for P0 feature construction (approved P0-B2).

Read-only mapping from ``named_parameters()`` to module path, layer index,
coarse layer type, depth ratio and optimizer param-group index.  This is the
stable index used by per-layer / per-module features.

Nothing here mutates a model, parameter, gradient or optimizer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import torch


@dataclass(frozen=True)
class ParameterEntry:
    index: int
    name: str
    module_path: str
    shape: List[int]
    numel: int
    requires_grad: bool
    layer_index: Optional[int]
    layer_type: str
    depth_ratio: float
    no_weight_decay: bool
    param_group: Optional[int]
    aliases: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _layer_index(name: str) -> Optional[int]:
    parts = name.split(".")
    for i, part in enumerate(parts[:-1]):
        if part == "blocks":
            try:
                return int(parts[i + 1])
            except (IndexError, ValueError):
                return None
    return None


def _layer_type(name: str) -> str:
    if ".blocks." in name or name.startswith("blocks."):
        return "block"
    if "x_embedder" in name:
        return "patch_embed"
    if "y_embedder" in name or "noise_labels" in name:
        return "condition_embed"
    if "final_layer" in name:
        return "final_layer"
    if "pos_embed" in name:
        return "positional_buffer"
    return "other"


def _depth_ratio(name: str, num_blocks: Optional[int]) -> float:
    index = _layer_index(name)
    if index is None or not num_blocks or num_blocks <= 1:
        return 0.0
    return float(index) / float(num_blocks - 1)


def _param_group_map(optimizer: Optional[torch.optim.Optimizer]) -> Dict[int, int]:
    if optimizer is None:
        return {}
    out: Dict[int, int] = {}
    for group_index, group in enumerate(optimizer.param_groups):
        for param in group.get("params", []):
            out[id(param)] = group_index
    return out


def _infer_num_blocks(model: torch.nn.Module) -> Optional[int]:
    """Infer block count from common config layouts; never guesses a value."""
    for holder_name in ("cfg", "config"):
        holder = getattr(model, holder_name, None)
        if holder is None:
            continue
        for path in ("num_blocks", "model.num_blocks", "net.num_blocks"):
            value = holder
            for part in path.split("."):
                value = value.get(part) if isinstance(value, dict) else getattr(value, part, None)
                if value is None:
                    break
            if value is not None:
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return None
    return None


def build_parameter_registry(
    model: torch.nn.Module,
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    num_blocks: Optional[int] = None,
) -> List[ParameterEntry]:
    """Build a stable registry from all parameter aliases.

    Shared parameters are emitted once with their first ``named_parameters``
    name as the stable primary name, and every registered alias is recorded in
    ``aliases``.  ``named_parameters(remove_duplicate=False)`` is used so tied
    weights do not silently lose their module attribution.
    """
    if num_blocks is None:
        num_blocks = _infer_num_blocks(model)
    if num_blocks is None and any(".blocks." in name or name.startswith("blocks.") for name, _ in model.named_parameters()):
        raise ValueError(
            "num_blocks could not be inferred; pass num_blocks explicitly for block depth ratios"
        )
    group_map = _param_group_map(optimizer)
    records: List[Dict[str, Any]] = []
    by_param_id: Dict[int, int] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        param_id = id(param)
        if param_id in by_param_id:
            records[by_param_id[param_id]]["aliases"].append(name)
            continue
        by_param_id[param_id] = len(records)
        records.append(
            {
                "name": name,
                "param": param,
                "aliases": [name],
            }
        )

    entries: List[ParameterEntry] = []
    for index, record in enumerate(records):
        param = record["param"]
        name = record["name"]
        entries.append(
            ParameterEntry(
                index=index,
                name=name,
                module_path=".".join(name.split(".")[:-1]),
                shape=list(param.shape),
                numel=int(param.numel()),
                requires_grad=bool(param.requires_grad),
                layer_index=_layer_index(name),
                layer_type=_layer_type(name),
                depth_ratio=_depth_ratio(name, num_blocks),
                no_weight_decay=bool(getattr(param, "no_weight_decay", False)),
                param_group=group_map.get(id(param)),
                aliases=list(record["aliases"]),
            )
        )
    return entries


def validate_registry(
    registry: Sequence[ParameterEntry], model: torch.nn.Module
) -> Dict[str, List[str]]:
    """Check registry consistency with the model; read-only."""
    errors: List[str] = []
    warnings: List[str] = []
    named = dict(model.named_parameters())
    if len(registry) != len(named):
        errors.append(f"registry has {len(registry)} entries, model has {len(named)}")
    seen = set()
    for entry in registry:
        if entry.name in seen:
            errors.append(f"duplicate registry name: {entry.name}")
        seen.add(entry.name)
        param = named.get(entry.name)
        if param is None:
            errors.append(f"registry name not found in model: {entry.name}")
            continue
        if list(param.shape) != entry.shape:
            errors.append(f"shape mismatch for {entry.name}: {entry.shape} vs {list(param.shape)}")
        if bool(param.requires_grad) != entry.requires_grad:
            errors.append(f"requires_grad mismatch for {entry.name}")
    missing = set(named) - seen
    if missing:
        errors.append(f"model parameters missing from registry: {sorted(missing)[:5]}")
    if any(entry.param_group is None for entry in registry):
        warnings.append("some parameters are not mapped to an optimizer param group")
    return {"errors": errors, "warnings": warnings}


def group_registry_by_layer(registry: Sequence[ParameterEntry]) -> Dict[str, List[ParameterEntry]]:
    """Group entries by layer/prefix; deterministic ordering."""
    groups: Dict[str, List[ParameterEntry]] = {}
    for entry in registry:
        key = entry.module_path or entry.name
        groups.setdefault(key, []).append(entry)
    return groups
