"""Programmatic Dev/Final isolation for FID evaluation (P0-C).

This module does not implement the detector or FID math.  It enforces the
frozen protocol around evaluation:

* Dev and Final references are distinct roles and distinct files;
* reference statistics are hashed and verified before evaluation;
* Final evaluation is one-shot for a given checkpoint/NFE and cannot be used
  for candidate selection;
* results are traceable to config, checkpoint, NFE, seed, and code version.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable

FID_PROTOCOL_VERSION = "bgc-fid-isolation-v1"


class FIDProtocolError(RuntimeError):
    pass


class FIDSplit(str, Enum):
    DEV = "dev"
    FINAL = "final"


@dataclass(frozen=True)
class ReferenceStats:
    path: str
    split: FIDSplit
    sha256: str
    detector_id: str
    preprocess_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationSpec:
    config_id: str
    checkpoint_id: str
    checkpoint_sha256: str
    split: FIDSplit
    nfe: int
    eval_seed: int = 0
    frame_seed: int = 1
    code_version: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationResult:
    spec: EvaluationSpec
    reference_sha256: str
    fid: float
    count: int
    protocol_version: str = FID_PROTOCOL_VERSION

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["spec"]["split"] = self.spec.split.value
        payload["protocol_version"] = self.protocol_version
        return payload


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FIDGuard:
    def __init__(self, *, expected_detector_id: str, expected_preprocess_id: str):
        self.expected_detector_id = expected_detector_id
        self.expected_preprocess_id = expected_preprocess_id
        self._references: dict[FIDSplit, ReferenceStats] = {}
        self._results: list[EvaluationResult] = []
        self._final_keys: set[tuple[str, str, int]] = set()
        self._final_checkpoint_hashes: dict[tuple[str, int], str] = {}

    def register_reference(
        self,
        path: str,
        split: FIDSplit | str,
        *,
        detector_id: str | None = None,
        preprocess_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ReferenceStats:
        split = FIDSplit(split)
        if not os.path.isfile(path):
            raise FIDProtocolError(f"Reference stats file does not exist: {path}")
        detector = self.expected_detector_id if detector_id is None else detector_id
        preprocess = (
            self.expected_preprocess_id if preprocess_id is None else preprocess_id
        )
        if detector != self.expected_detector_id:
            raise FIDProtocolError("Reference detector identity mismatch.")
        if preprocess != self.expected_preprocess_id:
            raise FIDProtocolError("Reference preprocessing identity mismatch.")
        reference = ReferenceStats(
            path=os.path.abspath(path),
            split=split,
            sha256=sha256_file(path),
            detector_id=detector,
            preprocess_id=preprocess,
            metadata=metadata or {},
        )
        existing = self._references.get(split)
        if existing is not None:
            if existing.path == reference.path and existing.sha256 == reference.sha256:
                return existing
            raise FIDProtocolError(
                f"Reference for split {split.value!r} is already registered with a "
                "different path/hash; Dev/Final and finalist references must not be "
                "replaced."
            )
        self._references[split] = reference
        return reference

    def _reference_for(self, split: FIDSplit) -> ReferenceStats:
        reference = self._references.get(split)
        if reference is None:
            raise FIDProtocolError(f"No reference stats registered for split {split.value!r}.")
        current = sha256_file(reference.path)
        if current != reference.sha256:
            raise FIDProtocolError(
                f"Reference stats hash mismatch for {split.value!r}: "
                f"expected {reference.sha256}, got {current}."
            )
        return reference

    def evaluate(
        self,
        spec: EvaluationSpec,
        evaluator: Callable[[EvaluationSpec, ReferenceStats], tuple[float, int]],
    ) -> EvaluationResult:
        spec = EvaluationSpec(**{**asdict(spec), "split": FIDSplit(spec.split)})
        reference = self._reference_for(spec.split)
        if spec.split == FIDSplit.FINAL:
            key = (spec.config_id, spec.checkpoint_id, int(spec.nfe))
            if key in self._final_keys:
                raise FIDProtocolError(
                    "Final FID has already been evaluated for this config/checkpoint/NFE."
                )
            checkpoint_key = (spec.config_id, int(spec.nfe))
            prior_hash = self._final_checkpoint_hashes.get(checkpoint_key)
            if prior_hash is not None and prior_hash != spec.checkpoint_sha256:
                raise FIDProtocolError(
                    "Final evaluation checkpoint hash does not match the previously "
                    "evaluated checkpoint for this config/NFE."
                )
        fid, count = evaluator(spec, reference)
        result = EvaluationResult(
            spec=spec,
            reference_sha256=reference.sha256,
            fid=float(fid),
            count=int(count),
        )
        if spec.split == FIDSplit.FINAL:
            self._final_keys.add((spec.config_id, spec.checkpoint_id, int(spec.nfe)))
            self._final_checkpoint_hashes[(spec.config_id, int(spec.nfe))] = (
                spec.checkpoint_sha256
            )
        self._results.append(result)
        return result

    def results_for_split(self, split: FIDSplit | str) -> list[EvaluationResult]:
        split = FIDSplit(split)
        return [result for result in self._results if result.spec.split == split]

    def select_shortlist(self, config_ids: list[str]) -> list[str]:
        """Selection may use Dev only; Final results are never selection inputs."""
        if self.results_for_split(FIDSplit.FINAL):
            raise FIDProtocolError(
                "Final FID results exist; candidate selection must be frozen "
                "before any Final evaluation is run."
            )
        return list(config_ids)

    def export_manifest(self) -> dict[str, Any]:
        return {
            "protocol_version": FID_PROTOCOL_VERSION,
            "detector_id": self.expected_detector_id,
            "preprocess_id": self.expected_preprocess_id,
            "references": {
                split.value: {
                    "path": reference.path,
                    "sha256": reference.sha256,
                    "metadata": reference.metadata,
                }
                for split, reference in self._references.items()
            },
            "results": [result.to_dict() for result in self._results],
        }

    def write_manifest(self, path: str) -> str:
        payload = json.dumps(self.export_manifest(), sort_keys=True, indent=2)
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp, path)
        return sha256_file(path)
