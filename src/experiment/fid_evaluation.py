"""Adapters between the existing evaluation output and the FID Dev/Final guard."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Mapping

from src.experiment.fid_protocol import (
    EvaluationSpec,
    FIDGuard,
    FIDProtocolError,
    FIDSplit,
    sha256_file,
)


def _manifest_final_keys(manifest_path: str) -> set[tuple[str, str, int]]:
    if not os.path.isfile(manifest_path):
        return set()
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    keys = set()
    for result in manifest.get("results", []):
        if result.get("spec", {}).get("split") == FIDSplit.FINAL.value:
            spec = result["spec"]
            keys.add((spec["config_id"], spec["checkpoint_id"], int(spec["nfe"])))
    return keys


def _infer_count(metric_name: str) -> int:
    """Infer the generated sample count from names like fid5k_full."""
    match = re.search(r"(\d+)(k)?_", metric_name)
    if match is None:
        return 0
    value = int(match.group(1))
    return value * 1000 if match.group(2) else value


def extract_fid_value(result_dict: Mapping[str, Any], metric_name: str) -> tuple[float, int]:
    """Extract a scalar FID and generated count from the evaluator's result dict."""
    metric = result_dict.get(metric_name)
    if metric is None:
        # The evaluator may prefix the metric with a resolution level.
        for key, value in result_dict.items():
            if key.startswith("fid") or key.startswith("joint"):
                metric = value
                break
    if metric is None:
        raise ValueError(f"Cannot find FID metric {metric_name!r} in results.")
    if not isinstance(metric, Mapping) and hasattr(metric, "items"):
        metric = dict(metric.items())
    if isinstance(metric, Mapping):
        inner = metric.get("results")
        if inner is not None:
            if not isinstance(inner, Mapping) and hasattr(inner, "items"):
                inner = dict(inner.items())
            metric = inner
    if isinstance(metric, Mapping):
        for key in ("fid", "value", "mean_fid"):
            if key in metric:
                count = metric.get("count")
                return float(metric[key]), int(count) if count is not None else _infer_count(metric_name)
        numeric = [float(value) for value in metric.values() if isinstance(value, (int, float))]
        if numeric:
            count = metric.get("count")
            return numeric[0], int(count) if count is not None else _infer_count(metric_name)
    if isinstance(metric, (int, float)):
        return float(metric), _infer_count(metric_name)
    raise ValueError(f"Unsupported FID result structure: {type(metric)!r}.")


def build_guard_from_config(cfg: Any) -> FIDGuard:
    fid_cfg = cfg.fid_guard
    guard = FIDGuard(
        expected_detector_id=str(fid_cfg.detector_id),
        expected_preprocess_id=str(fid_cfg.preprocess_id),
    )
    if fid_cfg.dev_reference is not None:
        guard.register_reference(
            fid_cfg.dev_reference,
            FIDSplit.DEV,
            detector_id=fid_cfg.detector_id,
            preprocess_id=fid_cfg.preprocess_id,
        )
    if fid_cfg.final_reference is not None:
        guard.register_reference(
            fid_cfg.final_reference,
            FIDSplit.FINAL,
            detector_id=fid_cfg.detector_id,
            preprocess_id=fid_cfg.preprocess_id,
        )
    return guard


def record_fid_result(
    cfg: Any,
    *,
    results: Mapping[str, Any],
    metric_name: str,
    checkpoint_path: str,
    checkpoint_id: str,
) -> Any:
    guard = build_guard_from_config(cfg)
    split = FIDSplit(str(cfg.fid_guard.split))
    manifest_path = cfg.fid_guard.manifest_path
    if split == FIDSplit.FINAL and manifest_path is not None:
        final_key = (str(cfg.fid_guard.config_id), str(checkpoint_id), int(cfg.fid_guard.nfe))
        if final_key in _manifest_final_keys(manifest_path):
            raise FIDProtocolError(
                "Final FID has already been recorded for this config/checkpoint/NFE."
            )
    spec = EvaluationSpec(
        config_id=str(cfg.fid_guard.config_id),
        checkpoint_id=checkpoint_id,
        checkpoint_sha256=sha256_file(checkpoint_path) if os.path.isfile(checkpoint_path) else str(cfg.fid_guard.checkpoint_sha256),
        split=split,
        nfe=int(cfg.fid_guard.nfe),
        eval_seed=int(cfg.fid_guard.eval_seed),
        frame_seed=int(cfg.fid_guard.frame_seed),
        code_version=str(cfg.fid_guard.code_version),
        metadata={
            "metric": metric_name,
            "reference": str(
                cfg.fid_guard.dev_reference
                if split == FIDSplit.DEV
                else cfg.fid_guard.final_reference
            ),
        },
    )

    def _evaluate(_spec, _reference):
        value, count = extract_fid_value(results, metric_name)
        return value, count

    result = guard.evaluate(spec, _evaluate)
    if cfg.fid_guard.manifest_path is not None and os.path.dirname(cfg.fid_guard.manifest_path):
        os.makedirs(os.path.dirname(cfg.fid_guard.manifest_path), exist_ok=True)
    if cfg.fid_guard.manifest_path is not None:
        guard.write_manifest(cfg.fid_guard.manifest_path)
    return result
