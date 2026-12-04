import copy
from types import SimpleNamespace

import pytest

from src.experiment.fid_protocol import (
    EvaluationSpec,
    FIDGuard,
    FIDProtocolError,
    FIDSplit,
    sha256_file,
)
from src.experiment.fid_evaluation import extract_fid_value, record_fid_result


def _guard(tmp_path):
    dev = tmp_path / "dev_stats.pt"
    final = tmp_path / "final_stats.pt"
    dev.write_bytes(b"dev-reference")
    final.write_bytes(b"final-reference")
    guard = FIDGuard(expected_detector_id="detector-v1", expected_preprocess_id="prep-v1")
    guard.register_reference(str(dev), FIDSplit.DEV)
    guard.register_reference(str(final), FIDSplit.FINAL)
    return guard, dev, final


def _spec(split, checkpoint_id="ckpt-a", config_id="U-d0.1", nfe=1):
    return EvaluationSpec(
        config_id=config_id,
        checkpoint_id=checkpoint_id,
        checkpoint_sha256="a" * 64,
        split=split,
        nfe=nfe,
    )


def test_dev_and_final_use_distinct_references_and_are_traceable(tmp_path):
    guard, dev, final = _guard(tmp_path)
    dev_result = guard.evaluate(_spec(FIDSplit.DEV), lambda spec, ref: (1.25, 5000))
    final_result = guard.evaluate(_spec(FIDSplit.FINAL), lambda spec, ref: (2.5, 5000))
    assert dev_result.reference_sha256 == sha256_file(str(dev))
    assert final_result.reference_sha256 == sha256_file(str(final))
    assert dev_result.fid == 1.25 and final_result.fid == 2.5
    assert guard.results_for_split(FIDSplit.DEV) == [dev_result]
    assert guard.results_for_split(FIDSplit.FINAL) == [final_result]


def test_final_is_one_shot_and_cannot_be_used_for_selection(tmp_path):
    guard, *_ = _guard(tmp_path)
    spec = _spec(FIDSplit.FINAL)
    guard.evaluate(spec, lambda spec, ref: (2.0, 5000))
    with pytest.raises(FIDProtocolError):
        guard.evaluate(spec, lambda spec, ref: (2.0, 5000))
    with pytest.raises(FIDProtocolError):
        guard.select_shortlist(["U-d0.1"])


def test_reference_hash_mismatch_and_missing_reference_fail_closed(tmp_path):
    guard, dev, final = _guard(tmp_path)
    dev.write_bytes(b"tampered")
    with pytest.raises(FIDProtocolError):
        guard.evaluate(_spec(FIDSplit.DEV), lambda spec, ref: (1.0, 5000))

    guard2 = FIDGuard(expected_detector_id="detector-v1", expected_preprocess_id="prep-v1")
    with pytest.raises(FIDProtocolError):
        guard2.register_reference(str(tmp_path / "missing.pt"), FIDSplit.DEV)


def test_manifest_records_protocol_reference_hashes_without_final_reuse(tmp_path):
    guard, dev, final = _guard(tmp_path)
    guard.evaluate(_spec(FIDSplit.DEV), lambda spec, ref: (1.0, 5000))
    manifest = guard.export_manifest()
    assert manifest["protocol_version"]
    assert manifest["references"]["dev"]["sha256"] == sha256_file(str(dev))
    assert manifest["references"]["final"]["sha256"] == sha256_file(str(final))
    assert guard.select_shortlist(["U-d0.1"]) == ["U-d0.1"]


def test_extract_fid_value_supports_evaluator_result_shapes():
    assert extract_fid_value({"fid": 1.5}, "fid") == (1.5, 0)
    assert extract_fid_value({"metric": {"fid": 2.5, "count": 5000}}, "metric") == (2.5, 5000)
    assert extract_fid_value({"fid50k_full": 3.5}, "anything") == (3.5, 0)
    assert extract_fid_value(
        {"fid5k_full": {"results": {"fid5k_full_None": 263.48, "fid5k_full_1x256x256_None": 263.48}}},
        "fid5k_full",
    ) == (263.48, 5000)


def test_evaluation_entry_records_dev_result_and_rejects_final_reuse(tmp_path):
    dev = tmp_path / "dev.pkl"
    final = tmp_path / "final.pkl"
    dev.write_bytes(b"dev")
    final.write_bytes(b"final")
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"checkpoint")
    cfg = SimpleNamespace(
        fid_guard=SimpleNamespace(
            enabled=True,
            split="dev",
            config_id="U-d0.1",
            checkpoint_id="ckpt.pt",
            checkpoint_sha256=sha256_file(str(ckpt)),
            nfe=1,
            eval_seed=0,
            frame_seed=1,
            detector_id="detector-v1",
            preprocess_id="prep-v1",
            dev_reference=str(dev),
            final_reference=str(final),
            manifest_path=str(tmp_path / "fid-manifest.json"),
            code_version="test",
        )
    )
    result = record_fid_result(
        cfg,
        results={"fid": 1.25},
        metric_name="fid",
        checkpoint_path=str(ckpt),
        checkpoint_id="ckpt.pt",
    )
    assert result.fid == 1.25
    assert (tmp_path / "fid-manifest.json").is_file()

    cfg.fid_guard.split = "final"
    final_result = record_fid_result(
        cfg,
        results={"fid": 2.0},
        metric_name="fid",
        checkpoint_path=str(ckpt),
        checkpoint_id="ckpt.pt",
    )
    assert final_result.fid == 2.0
    with pytest.raises(FIDProtocolError):
        record_fid_result(
            cfg,
            results={"fid": 2.0},
            metric_name="fid",
            checkpoint_path=str(ckpt),
            checkpoint_id="ckpt.pt",
        )
