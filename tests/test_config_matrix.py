import pytest

from src.experiment.config_matrix import (
    CANDIDATE_DELTA_VALUES,
    MATRIX_VERSION,
    ConfigPath,
    MatrixError,
    build_53_config_matrix,
    matrix_manifest,
    validate_config_matrix,
)


def test_frozen_53_config_counts_and_ids_are_unique():
    configs = build_53_config_matrix()
    assert len(configs) == 53
    assert len({config.config_id for config in configs}) == 53
    counts = {path.value: 0 for path in ConfigPath}
    for config in configs:
        counts[config.category.value] += 1
    assert counts == {"C0": 1, "U": 4, "I0": 16, "I1": 16, "I2": 16}
    assert all(config.matrix_version == MATRIX_VERSION for config in configs)
    assert all("delta_values_candidate" in config.pending_parameters for config in configs)


def test_i1_i2_sources_are_unprotected_and_match_delta():
    configs = build_53_config_matrix()
    by_id = {config.config_id: config for config in configs}
    for config in configs:
        if config.category in (ConfigPath.I1, ConfigPath.I2):
            source = by_id[config.source_checkpoint_config_id]
            assert source.category == ConfigPath.U
            assert source.delta == config.delta
            assert source.seed == config.seed


def test_matrix_budget_relations_are_enforced():
    configs = build_53_config_matrix(n_pilot=100, n_pre=1000, n_main=5000, n_post=4000)
    assert all(config.budget["n_main"] == config.budget["n_pre"] + config.budget["n_post"] for config in configs)
    with pytest.raises(MatrixError):
        build_53_config_matrix(n_pilot=100, n_pre=1000, n_main=5000, n_post=3000)
    with pytest.raises(MatrixError):
        build_53_config_matrix(delta_values=(0.05, 0.1, 0.2))


def test_manifest_reports_candidate_delta_status_without_freezing_values():
    configs = build_53_config_matrix(delta_values=(0.05, 0.1, 0.2, 0.5))
    manifest = matrix_manifest(configs)
    assert manifest["unique_config_count"] == 53
    assert manifest["delta_values_are_candidates"] is True
    assert manifest["category_counts"] == {"C0": 1, "U": 4, "I0": 16, "I1": 16, "I2": 16}
    assert CANDIDATE_DELTA_VALUES == (0.05, 0.1, 0.2, 0.5)
