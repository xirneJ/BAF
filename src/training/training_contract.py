"""Training-contract reader for P0 (approved P0-B1).

Read-only helpers that describe the *actual* training configuration and
optimizer behaviour.  Nothing here mutates an optimizer, a parameter, a
gradient or the training loop.

The contract is intentionally a plain data object so it can be logged,
serialized and asserted in CPU tests.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import torch


def _get(obj: Any, path: str, default: Any = None) -> Any:
    """Read ``obj.path.to.value`` from dicts or attribute objects."""
    cur = obj
    for part in path.split("."):
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(part, default)
        else:
            cur = getattr(cur, part, default)
    return cur


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    return bool(value)


def _as_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None:
        return default
    return float(value)


@dataclass(frozen=True)
class OptimizerGroupContract:
    index: int
    lr: Optional[float]
    weight_decay: Optional[float]
    betas: Optional[List[float]]
    eps: Optional[float]
    num_params: int


@dataclass
class TrainingContract:
    optimizer_class: Optional[str]
    optimizer_groups: List[OptimizerGroupContract]
    optimizer_step_semantics: str
    optimizer_weight_decay_mode: str
    amp_autocast: bool
    amp_act_dtype: Optional[str]
    grad_scaler_enabled: bool
    grad_scaler_class: Optional[str]
    loss_scaling: float
    grad_clip_norm: Optional[float]
    grad_clip_value: Optional[float]
    grad_clip_fsdp_all_params: bool
    grad_nan_to_num: bool
    dp_strategy: Optional[str]
    num_accum_rounds: Optional[int]
    batch_size: Optional[int]
    batch_gpu: Optional[int]
    training_stats_step: Optional[int]
    optimizer_state_steps: List[Optional[int]]
    gradient_compensation: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def optimizer_weight_decay_mode(optimizer_class: Optional[str]) -> str:
    """Return the weight-decay semantics implied by the optimizer class.

    ``torch.optim.AdamW`` is decoupled; ``torch.optim.Adam``/``SGD`` apply
    weight decay through the gradient/moment path (coupled).  Unknown/custom
    optimizers are not guessed.
    """
    cls = optimizer_class or ""
    if "AdamW" in cls:
        return "decoupled"
    if any(name in cls for name in ("Adam", "SGD")):
        return "coupled"
    return "unknown"


def optimizer_class_name(optimizer: torch.optim.Optimizer) -> str:
    cls = type(optimizer)
    return f"{cls.__module__}.{cls.__name__}"


def read_optimizer_contract(optimizer: torch.optim.Optimizer) -> List[OptimizerGroupContract]:
    """Read optimizer param-group hyper-parameters without mutating state."""
    groups: List[OptimizerGroupContract] = []
    for index, group in enumerate(optimizer.param_groups):
        betas = group.get("betas")
        groups.append(
            OptimizerGroupContract(
                index=index,
                lr=_as_float(group.get("lr")),
                weight_decay=_as_float(group.get("weight_decay")),
                betas=[float(b) for b in betas] if betas is not None else None,
                eps=_as_float(group.get("eps")),
                num_params=len(group.get("params", [])),
            )
        )
    return groups


def optimizer_state_steps(optimizer: torch.optim.Optimizer) -> List[Optional[int]]:
    """Return each parameter's optimizer state step, or ``None``.

    The value is the step stored in ``optimizer.state[p]`` (the value used by
    the optimizer's bias correction after its increment).  This helper is
    read-only and never advances any state.
    """
    steps: List[Optional[int]] = []
    for group in optimizer.param_groups:
        for param in group.get("params", []):
            state = optimizer.state.get(param, {})
            step = state.get("step")
            if step is None:
                steps.append(None)
            elif isinstance(step, torch.Tensor):
                steps.append(int(step.item()))
            else:
                steps.append(int(step))
    return steps


def build_training_contract(
    cfg: Any,
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    data_batch_info: Any = None,
    loss_fn: Any = None,
    grad_scaler: Any = None,
    training_stats_step: Optional[int] = None,
) -> TrainingContract:
    """Build a read-only description of the actual training contract.

    ``cfg`` may be a nested ``dict``, ``EasyDict``, ``DictConfig`` or any
    attribute object.  Missing entries are recorded as ``None`` / defaults and
    listed in ``notes`` rather than silently assumed.

    ``grad_scaler`` must be the actual scaler object when available; the
    contract does not infer enabled status from config alone.  Likewise,
    ``training_stats_step`` must be supplied explicitly and is never derived
    from the optimizer state step.
    """
    notes: List[str] = []

    optimizer_class = optimizer_class_name(optimizer) if optimizer is not None else _get(
        cfg, "model.optim.class_name"
    )
    if optimizer is None:
        notes.append("optimizer object not supplied; read class_name from config")
    groups = read_optimizer_contract(optimizer) if optimizer is not None else []
    state_steps = optimizer_state_steps(optimizer) if optimizer is not None else []

    if grad_scaler is None:
        notes.append(
            "actual GradScaler object not supplied; grad_scaler_enabled is recorded as False"
        )
        scaler_enabled = False
        scaler_class = None
    else:
        scaler_class = f"{type(grad_scaler).__module__}.{type(grad_scaler).__name__}"
        if hasattr(grad_scaler, "is_enabled"):
            scaler_enabled = bool(grad_scaler.is_enabled())
        else:
            scaler_enabled = True
    if training_stats_step is None:
        notes.append("training_stats_step not supplied; recorded as None (not inferred)")
    if _as_bool(_get(cfg, "model.use_autocast_grad_scaler", False)) and not scaler_enabled:
        notes.append(
            "config requests use_autocast_grad_scaler but no enabled actual scaler was supplied"
        )

    grad_clip = _get(cfg, "model.grad_clip", None)
    if grad_clip is None:
        notes.append("model.grad_clip missing; contract records None")

    gc_cfg = _get(cfg, "loss.gradient_compensation", None)
    if isinstance(gc_cfg, dict):
        gc_dict = dict(gc_cfg)
    else:
        gc_dict = {
            "enabled": _get(gc_cfg, "enabled", False) if gc_cfg is not None else False,
            "mode": _get(gc_cfg, "mode", None),
            "strategy": _get(gc_cfg, "strategy", None),
        }

    num_accum = _get(data_batch_info, "num_accum_rounds", None) if data_batch_info is not None else None
    batch_size = _get(data_batch_info, "batch_size", None) if data_batch_info is not None else None
    batch_gpu = _get(data_batch_info, "batch_gpu", None) if data_batch_info is not None else None
    if data_batch_info is None:
        notes.append("data_batch_info not supplied; accumulation fields are None")

    contract = TrainingContract(
        optimizer_class=optimizer_class,
        optimizer_groups=groups,
        optimizer_step_semantics=(
            "optimizer internal step is incremented before bias correction; "
            "baseline/actual use the parameter-level post-update step t_p"
        ),
        optimizer_weight_decay_mode=optimizer_weight_decay_mode(optimizer_class),
        amp_autocast=_as_bool(_get(cfg, "model.autocast", False)),
        amp_act_dtype=_get(cfg, "model.act_dtype", None),
        grad_scaler_enabled=scaler_enabled,
        grad_scaler_class=scaler_class,
        loss_scaling=float(_get(cfg, "model.loss_scaling", 1.0)),
        grad_clip_norm=_as_float(_get(grad_clip, "norm", None)),
        grad_clip_value=_as_float(_get(grad_clip, "value", None)),
        grad_clip_fsdp_all_params=_as_bool(_get(grad_clip, "fsdp_clip_all_params", True)),
        grad_nan_to_num=_as_bool(_get(cfg, "training.grad_nan_to_num", False)),
        dp_strategy=_get(cfg, "training.dp.strategy", None),
        num_accum_rounds=int(num_accum) if num_accum is not None else None,
        batch_size=int(batch_size) if batch_size is not None else None,
        batch_gpu=int(batch_gpu) if batch_gpu is not None else None,
        training_stats_step=training_stats_step,
        optimizer_state_steps=state_steps,
        gradient_compensation=gc_dict,
        notes=notes,
    )
    return contract


def validate_contract(contract: TrainingContract) -> Dict[str, List[str]]:
    """Return ``{"errors": [...], "warnings": [...]}`` for a contract."""
    errors: List[str] = []
    warnings: List[str] = []

    cls = contract.optimizer_class or ""
    if not any(name in cls for name in ("Adam", "AdamW", "SGD")):
        errors.append(f"unsupported optimizer class: {contract.optimizer_class!r}")
    if "SGD" in cls:
        warnings.append("SGD contract: Adam-specific bias-correction features are not applicable")
    if contract.amp_autocast and contract.loss_scaling != 1.0:
        errors.append("autocast requires loss_scaling == 1.0 in this repository")
    if contract.grad_scaler_enabled and contract.loss_scaling != 1.0:
        warnings.append("GradScaler + non-unit loss_scaling needs explicit verification")
    if contract.optimizer_groups:
        for group in contract.optimizer_groups:
            if group.betas is not None and len(group.betas) != 2:
                errors.append(f"param group {group.index}: betas must have two entries")
            if group.eps is not None and group.eps <= 0:
                errors.append(f"param group {group.index}: eps must be positive")
    if contract.gradient_compensation.get("enabled") and contract.dp_strategy == "fsdp":
        warnings.append("BGC currently rejects FSDP; confirm the actual launcher overrides this")
    return {"errors": errors, "warnings": warnings}
