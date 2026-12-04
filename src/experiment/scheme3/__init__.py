"""Scheme-3 P1 building blocks.

These modules implement the frozen R3 primitives independently of the BGC
I1/I2 code.  They are CPU-testable and do not start training by themselves.
"""

from src.experiment.scheme3.inputs import build_i1_features, build_i4_features
from src.experiment.scheme3.compensation import (
    CompensationOutput,
    V1A,
    V1B,
    build_compensation,
    fixed_norm_compensation,
)
from src.experiment.scheme3.countsketch import (
    CountSketchMapping,
    build_countsketch_mapping,
)
from src.experiment.scheme3.t1 import (
    FunctionalAdamState,
    t1_hrel_loss,
)
from src.experiment.scheme3.t2 import T2EMA, j2a_loss
from src.experiment.scheme3.metadata import (
    Scheme3CheckpointMetadata,
    build_scheme3_checkpoint_metadata,
    state_dict_hash,
)
from src.experiment.scheme3.checkpoint import (
    attach_scheme3_metadata,
    read_scheme3_metadata,
    validate_scheme3_metadata,
)

__all__ = [
    "build_i1_features",
    "build_i4_features",
    "CompensationOutput",
    "V1A",
    "V1B",
    "build_compensation",
    "fixed_norm_compensation",
    "CountSketchMapping",
    "build_countsketch_mapping",
    "FunctionalAdamState",
    "t1_hrel_loss",
    "T2EMA",
    "j2a_loss",
    "Scheme3CheckpointMetadata",
    "build_scheme3_checkpoint_metadata",
    "state_dict_hash",
    "attach_scheme3_metadata",
    "read_scheme3_metadata",
    "validate_scheme3_metadata",
]
