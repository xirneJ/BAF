from src.experiment import scheme3_p1 as p1


def test_scheme3_p1_has_eight_unique_configs():
    configs = p1.list_configs()
    assert len(configs) == 8
    assert len({c.config_id for c in configs}) == 8
    assert {(c.input_mode, c.objective, c.variant) for c in configs} == {
        (i, t, a)
        for i in p1.INPUT_MODES
        for t in p1.OBJECTIVE_MODES
        for a in p1.VARIANTS
    }


def test_scheme3_p1_seed_mapping_and_t_sharing():
    expected = {
        ("I1", "V1-a"): 1001,
        ("I1", "V1-b"): 1002,
        ("I4", "V1-a"): 1003,
        ("I4", "V1-b"): 1004,
    }
    for config in p1.list_configs():
        assert config.init_seed == expected[(config.input_mode, config.variant)]
        assert config.training_seed == 0
        assert config.rho == 0.1
    for input_mode in p1.INPUT_MODES:
        for variant in p1.VARIANTS:
            seeds = {
                c.init_seed
                for c in p1.list_configs()
                if c.input_mode == input_mode and c.variant == variant
            }
            assert len(seeds) == 1


def test_scheme3_p1_status_and_pending_parameters_are_explicit():
    for config in p1.list_configs():
        assert config.status == p1.ConfigStatus.DESIGN_CANDIDATE
        assert config.n_main == 5000
        assert config.n_total == 40000
        assert config.global_batch == 256
        assert "N_main" not in config.pending_parameters
        assert "batch_size" not in config.pending_parameters
        assert "sigma_noise" in config.pending_parameters
        assert "batch_gpu" in config.pending_parameters
        assert "world_size" in config.pending_parameters


def test_scheme3_p1_lookup_and_hash():
    config = p1.get_config("I1-T1g-V1a")
    assert config.init_seed == 1001
    assert config.config_hash() == config.config_hash()
    assert config.config_id in p1.CONFIG_BY_ID
