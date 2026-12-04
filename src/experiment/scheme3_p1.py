"""Scheme-3 P1 configuration registry.

This module only registers the eight design configurations and their
initialisation seeds.  It deliberately does not implement the compensation
network, T1/T2 objectives, evaluation, or training entry point; those remain
separate implementation work.

Definitions are taken from the scheme-3 research plan:
    I in {I1, I4}
    T in {T1-g-b, T2-J2-A}
    A in {V1-a, V1-b}
    eight configurations, rho = 0.1, training seed = 0
    compensation-network init seeds: 1001/1002/1003/1004

The T1/T2 sharing rule for the same I/A pair is a plan recommendation, not a
source-verified fact.  It is recorded explicitly as such.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

SCHEME3_P1_VERSION = "scheme3-p1-config-v1"

INPUT_MODES = ("I1", "I4")
OBJECTIVE_MODES = ("T1-g-b", "T2-J2-A")
VARIANTS = ("V1-a", "V1-b")

# From the scheme-3 plan §2.4.3: init_seed is for the compensation network only.
INIT_SEEDS: dict[tuple[str, str], int] = {
    ("I1", "V1-a"): 1001,
    ("I1", "V1-b"): 1002,
    ("I4", "V1-a"): 1003,
    ("I4", "V1-b"): 1004,
}

TRAINING_SEED = 0
RHO = 0.1
N_MAIN = 5000
N_TOTAL = 8 * N_MAIN
GLOBAL_BATCH = 256
SHARED_INIT_CHECKPOINT = "alphaflow-B-2-finetune-init.pt"

# Not frozen by this module.  User-confirmed N_main=5000, N_total=40000 and
# GLOBAL_BATCH=256 are recorded as fixed fields below; implementation-specific
# batch decomposition and evaluation noise remain pending.
PENDING_PARAMETERS: tuple[str, ...] = (
    "batch_gpu",
    "num_accum_rounds",
    "world_size",
    "sigma_noise",
)


class Scheme3P1Error(RuntimeError):
    pass


class ConfigStatus(str, Enum):
    DESIGN_CANDIDATE = "design_candidate"
    FROZEN = "frozen"


@dataclass(frozen=True)
class Scheme3P1Config:
    config_id: str
    input_mode: str
    objective: str
    variant: str
    init_seed: int
    training_seed: int = TRAINING_SEED
    rho: float = RHO
    n_main: int = N_MAIN
    n_total: int = N_TOTAL
    global_batch: int = GLOBAL_BATCH
    shared_init_checkpoint: str = SHARED_INIT_CHECKPOINT
    status: ConfigStatus = ConfigStatus.DESIGN_CANDIDATE
    pending_parameters: tuple[str, ...] = field(default_factory=lambda: PENDING_PARAMETERS)

    def __post_init__(self) -> None:
        if self.input_mode not in INPUT_MODES:
            raise Scheme3P1Error(f"Unknown input mode: {self.input_mode!r}")
        if self.objective not in OBJECTIVE_MODES:
            raise Scheme3P1Error(f"Unknown objective: {self.objective!r}")
        if self.variant not in VARIANTS:
            raise Scheme3P1Error(f"Unknown variant: {self.variant!r}")
        if self.init_seed != INIT_SEEDS[(self.input_mode, self.variant)]:
            raise Scheme3P1Error(
                f"init_seed mismatch for {(self.input_mode, self.variant)}: "
                f"{self.init_seed}"
            )
        if self.training_seed != TRAINING_SEED:
            raise Scheme3P1Error("Training seed must remain 0 in the current design.")
        if self.rho != RHO:
            raise Scheme3P1Error("Scheme-3 rho must remain 0.1 in the current design.")
        if self.n_main != N_MAIN or self.n_total != N_TOTAL:
            raise Scheme3P1Error(
                "Scheme-3 confirmed budget is N_main=5000 and N_total=40000."
            )
        if self.global_batch != GLOBAL_BATCH:
            raise Scheme3P1Error("Scheme-3 confirmed global batch is 256.")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        payload["config_hash"] = self.config_hash()
        return payload

    def config_hash(self) -> str:
        payload = asdict(self)
        payload["status"] = self.status.value
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()


def _config_id(input_mode: str, objective: str, variant: str) -> str:
    objective_tag = {
        "T1-g-b": "T1g",
        "T2-J2-A": "T2J2A",
    }[objective]
    return f"{input_mode}-{objective_tag}-{variant.replace('-', '')}"


def build_configs() -> tuple[Scheme3P1Config, ...]:
    configs: list[Scheme3P1Config] = []
    for input_mode in INPUT_MODES:
        for objective in OBJECTIVE_MODES:
            for variant in VARIANTS:
                configs.append(
                    Scheme3P1Config(
                        config_id=_config_id(input_mode, objective, variant),
                        input_mode=input_mode,
                        objective=objective,
                        variant=variant,
                        init_seed=INIT_SEEDS[(input_mode, variant)],
                    )
                )
    return tuple(configs)


def validate_configs(configs: tuple[Scheme3P1Config, ...]) -> None:
    expected = {
        (i, t, a)
        for i in INPUT_MODES
        for t in OBJECTIVE_MODES
        for a in VARIANTS
    }
    actual = {(c.input_mode, c.objective, c.variant) for c in configs}
    if actual != expected:
        raise Scheme3P1Error(f"Scheme-3 P1 matrix mismatch: {actual ^ expected}")
    ids = [c.config_id for c in configs]
    if len(ids) != len(set(ids)):
        raise Scheme3P1Error("Scheme-3 P1 config IDs are not unique.")
    # T1/T2 share the same init seed for a given I/A pair.  This is the planned
    # sharing rule; it is not a source-verified implementation fact.
    for input_mode in INPUT_MODES:
        for variant in VARIANTS:
            seeds = {
                c.init_seed
                for c in configs
                if c.input_mode == input_mode and c.variant == variant
            }
            if len(seeds) != 1:
                raise Scheme3P1Error(
                    f"T1/T2 init seeds differ for {(input_mode, variant)}: {seeds}"
                )


CONFIGS: tuple[Scheme3P1Config, ...] = build_configs()
validate_configs(CONFIGS)

CONFIG_BY_ID: dict[str, Scheme3P1Config] = {c.config_id: c for c in CONFIGS}


def get_config(config_id: str) -> Scheme3P1Config:
    try:
        return CONFIG_BY_ID[config_id]
    except KeyError as exc:
        raise Scheme3P1Error(f"Unknown scheme-3 P1 config_id: {config_id!r}") from exc


def list_configs() -> tuple[Scheme3P1Config, ...]:
    return CONFIGS
