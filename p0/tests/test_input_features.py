import torch

from src.training.input_features import (
    FeatureThresholds,
    HistoryState,
    IN1_NAMES,
    IN2_NAMES,
    IN3_NAMES,
    IN4_NAMES,
    IN5_NAMES,
    IN6_NAMES,
    LayerInput,
    _ema_observation_is_valid,
    _gradient_pair_validity,
    build_base_features,
    build_in1_features,
    build_in2_features,
    build_in3_features,
    build_in4_features,
    build_in5_features,
    build_in6_features,
    build_input_feature_bundle,
    compute_actual_directions,
    compute_baseline_directions,
    update_history_state,
)


def _layers(orthogonal=True):
    if orthogonal:
        gD = torch.tensor([1.0, 0.0], dtype=torch.float64)
        gI = torch.tensor([0.0, 1.0], dtype=torch.float64)
    else:
        gD = torch.tensor([1.0, 0.0], dtype=torch.float64)
        gI = 2.0 * gD
    return [
        LayerInput(
            name="blocks.0",
            gD=gD,
            gI=gI,
            m=torch.tensor([0.1, -0.2], dtype=torch.float64),
            v=torch.tensor([0.01, 0.04], dtype=torch.float64),
            theta=torch.tensor([0.3, -0.4], dtype=torch.float64),
            step=1,
            layer_type="block",
            depth_ratio=0.5,
        )
    ]


def test_base_features_are_eight_and_finite():
    block = build_base_features(
        _layers(), s_ref_D=1.0, s_ref_I=1.0, progress=0.1, lr_ratio=1.0
    )
    assert block.per_element.shape == (2, 8)
    assert block.names == [
        "gD_normed",
        "gI_normed",
        "log_rms_D_over_sref",
        "log_rms_I_over_sref",
        "progress",
        "lr_ratio",
        "mask_global_D",
        "mask_global_I",
    ]
    assert torch.isfinite(block.per_element).all()
    assert block.masks["sref_invalid_D"] is False


def test_zero_gradient_layer_does_not_produce_nan():
    layers = [
        LayerInput(
            name="blocks.0",
            gD=torch.zeros(3, dtype=torch.float64),
            gI=torch.zeros(3, dtype=torch.float64),
        )
    ]
    base = build_base_features(layers, s_ref_D=1.0, s_ref_I=1.0, progress=0.0, lr_ratio=1.0)
    in1 = build_in1_features(layers)
    in2 = build_in2_features(layers)
    assert torch.isfinite(base.per_element).all()
    assert torch.isfinite(in1.per_element).all()
    assert torch.isfinite(in2.per_element).all()
    assert base.masks["mask_global_D"] is False


def test_in1_dimension_and_names():
    block = build_in1_features(_layers())
    assert block.per_element.shape == (2, len(IN1_NAMES))
    assert len(block.names) == len(IN1_NAMES)
    assert torch.isfinite(block.per_element).all()


def test_in2_orthogonal_geometry():
    block = build_in2_features(_layers(orthogonal=True))
    assert block.per_element.shape == (2, len(IN2_NAMES))
    idx_cos = IN2_NAMES.index("cos")
    idx_orth = IN2_NAMES.index("orth")
    idx_eff = IN2_NAMES.index("r_eff")
    idx_cond_mask = IN2_NAMES.index("mask_cond")
    assert abs(float(block.per_element[0, idx_cos])) < 1e-12
    assert abs(float(block.per_element[0, idx_orth]) - 1.0) < 1e-12
    assert abs(float(block.per_element[0, idx_eff]) - 2.0) < 1e-12
    assert float(block.per_element[0, idx_cond_mask]) == 1.0


def test_in2_collinear_skips_cond_but_keeps_effrank():
    block = build_in2_features(_layers(orthogonal=False))
    idx_eff = IN2_NAMES.index("r_eff")
    idx_cond_mask = IN2_NAMES.index("mask_cond")
    idx_eff_mask = IN2_NAMES.index("mask_effrank")
    assert abs(float(block.per_element[0, idx_eff]) - 1.0) < 1e-10
    assert float(block.per_element[0, idx_cond_mask]) == 0.0
    assert float(block.per_element[0, idx_eff_mask]) == 1.0


def test_in3_dimension_and_defaults():
    layers = _layers()
    block = build_in3_features(
        layers,
        loss_stats={"L_D": 1.0, "L_I": -0.2, "L_total": 0.8},
        alphaflow_stats={"mean_t": 0.5},
    )
    assert block.per_element.shape == (2, len(block.names))
    assert torch.isfinite(block.per_element).all()


def test_baseline_and_actual_directions_are_distinct_and_pure():
    layers = _layers()
    m_before = [layer.m.clone() for layer in layers]
    v_before = [layer.v.clone() for layer in layers]
    baseline = compute_baseline_directions(layers, betas=(0.9, 0.95), eps=1e-8)
    for layer, u in zip(layers, baseline.u_base):
        g0 = layer.gD + layer.gI
        m = 0.9 * layer.m + 0.1 * g0
        v = 0.95 * layer.v + 0.05 * g0 * g0
        mhat = m / (1.0 - 0.9 ** layer.step)
        vhat = v / (1.0 - 0.95 ** layer.step)
        expected = mhat / (torch.sqrt(vhat) + 1e-8)
        assert torch.allclose(u, expected)
    actual = compute_actual_directions(
        layers,
        [torch.tensor([0.5, -0.5], dtype=torch.float64)],
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    assert not torch.allclose(actual["u_act"][0], baseline.u_base[0])
    skipped = compute_actual_directions(
        layers,
        [torch.tensor([0.5, -0.5], dtype=torch.float64)],
        skip_step=True,
    )
    assert skipped["skipped"] is True
    assert skipped["u_act"] is None
    for layer, m0, v0 in zip(layers, m_before, v_before):
        assert torch.equal(layer.m, m0)
        assert torch.equal(layer.v, v0)


def test_in4_and_in5_and_in6_dimensions():
    layers = _layers()
    baseline = compute_baseline_directions(layers)
    in4 = build_in4_features(layers, baseline)
    assert in4.per_element.shape == (2, len(IN4_NAMES))
    assert torch.isfinite(in4.per_element).all()

    state = HistoryState(
        prev_delta_g=torch.tensor([0.2, -0.1], dtype=torch.float64),
        prev_delta_theta=torch.tensor([0.05, 0.02], dtype=torch.float64),
        prev_gD=torch.tensor([0.9, 0.1], dtype=torch.float64),
        prev_gI=torch.tensor([0.1, 0.9], dtype=torch.float64),
    )
    in5 = build_in5_features(
        layers,
        history_state=state,
        current_losses={"L_D": 1.0, "L_I": 0.5},
        previous_losses={"L_D": 1.1, "L_I": 0.6},
    )
    assert in5.per_element.shape == (2, len(IN5_NAMES))
    assert torch.isfinite(in5.per_element).all()
    in6 = build_in6_features(layers)
    assert in6.per_element.shape == (2, len(IN6_NAMES))
    assert torch.isfinite(in6.per_element).all()


def test_history_update_returns_new_state_without_mutation():
    state = HistoryState()
    gD = torch.tensor([1.0, 0.0], dtype=torch.float64)
    gI = torch.tensor([0.0, 1.0], dtype=torch.float64)
    new_state = update_history_state(state, gD, gI, alpha_ema=0.5, window_size=2)
    assert new_state is not state
    assert state.ema_norm_D == 0.0
    assert len(state.window_norm_D) == 0
    assert new_state.ema_norm_D > 0.0
    assert len(new_state.window_norm_D) == 1


def test_zero_layer_in6_has_mask_zero():
    layers = [
        LayerInput(
            name="blocks.0",
            gD=torch.ones(2, dtype=torch.float64),
            gI=torch.ones(2, dtype=torch.float64),
            theta=torch.zeros(2, dtype=torch.float64),
            step=1,
        )
    ]
    block = build_in6_features(layers)
    idx_mask = IN6_NAMES.index("mask_theta_l")
    assert float(block.per_element[0, idx_mask]) == 0.0
    assert torch.isfinite(block.per_element).all()


def test_feature_bundle_concat_and_dimensions():
    layers = _layers()
    bundle = build_input_feature_bundle(
        layers,
        s_ref_D=1.0,
        s_ref_I=1.0,
        progress=0.1,
        lr_ratio=1.0,
        loss_stats={"L_D": 1.0, "L_I": 0.5},
    )
    assert "weighted AlphaFlow gradients" in bundle.info["gradient_definition"]
    assert bundle.dims["B"] == 8
    assert bundle.dims["IN1"] == len(IN1_NAMES)
    matrix = bundle.concat(["B", "IN2"])
    assert matrix.shape == (2, 8 + len(IN2_NAMES))
    assert len(bundle.names_concat(["B", "IN6"])) == 8 + len(IN6_NAMES)


def test_all_feature_blocks_detach_inputs():
    layers = _layers()
    for layer in layers:
        layer.gD.requires_grad_(True)
        layer.gI.requires_grad_(True)
        layer.theta.requires_grad_(True)
    for block in [
        build_base_features(layers, s_ref_D=1.0, s_ref_I=1.0, progress=0.1, lr_ratio=1.0),
        build_in1_features(layers),
        build_in2_features(layers),
        build_in6_features(layers),
    ]:
        assert block.per_element.requires_grad is False


def test_base_global_mask_zeroes_global_features_only():
    layers = _layers()
    thresholds = FeatureThresholds(eps_g_rel=10.0)
    block = build_base_features(
        layers,
        s_ref_D=1.0,
        s_ref_I=1.0,
        progress=0.1,
        lr_ratio=1.0,
        thresholds=thresholds,
    )
    assert block.masks["mask_global_D"] is False
    assert block.masks["mask_global_I"] is False
    for col in [0, 1, 2, 3]:
        assert torch.all(block.per_element[:, col] == 0)
    assert torch.all(block.per_element[:, 4] == 0.1)


def test_in1_layer_stats_zero_when_layer_mask_invalid():
    layers = [
        LayerInput(
            name="blocks.0",
            gD=torch.tensor([1e-15, -1e-15], dtype=torch.float64),
            gI=torch.tensor([1e-15, -1e-15], dtype=torch.float64),
        )
    ]
    block = build_in1_features(layers)
    for name in [
        "layer_mean_gD",
        "layer_std_gD",
        "layer_max_gD",
        "layer_rms_gD",
        "layer_sparsity_gD",
        "layer_q10_gD",
        "layer_q50_gD",
        "layer_q90_gD",
        "mask_layer_D",
    ]:
        assert float(block.per_element[0, IN1_NAMES.index(name)]) == 0.0
    assert torch.isfinite(block.per_element).all()


def test_in2_mask_gram_effrank_and_cond_are_independent():
    block = build_in2_features(_layers(orthogonal=False))
    assert block.masks["mask_gram_global"] is True
    assert block.masks["mask_gram_layers"] == [True]
    idx_eff_mask = IN2_NAMES.index("mask_effrank")
    idx_cond_mask = IN2_NAMES.index("mask_cond")
    assert float(block.per_element[0, idx_eff_mask]) == 1.0
    assert float(block.per_element[0, idx_cond_mask]) == 0.0


def test_in2_ema_features_require_valid_history():
    layers = _layers()
    no_history = build_in2_features(layers)
    assert no_history.masks["EMA_conf_available"] is False
    assert float(no_history.per_element[0, IN2_NAMES.index("EMA_conf")]) == 0.0
    state = HistoryState(ema_conf=0.2, ema_cos=-0.1, ema_observations=1)
    with_history = build_in2_features(layers, history_state=state)
    assert with_history.masks["EMA_conf_available"] is True
    assert abs(float(with_history.per_element[0, IN2_NAMES.index("EMA_conf")]) - 0.2) < 1e-12
    assert abs(float(with_history.per_element[0, IN2_NAMES.index("EMA_cos")]) + 0.1) < 1e-12


def test_in3_computes_ratio_and_per_sample_stats_with_availability():
    block = build_in3_features(
        _layers(),
        loss_stats={"L_D": 2.0, "L_I": 0.5},
        per_sample_loss=torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
    )
    assert abs(float(block.per_element[0, IN3_NAMES.index("L_I_over_L_D")]) - 0.25) < 1e-12
    assert abs(float(block.per_element[0, IN3_NAMES.index("per_sample_loss_mean")]) - 2.0) < 1e-12
    assert block.masks["IN3_availability"]["per_sample_loss_mean"] is True
    assert float(block.per_element[0, IN3_NAMES.index("positive_lp_fraction")]) == 0.0
    assert block.masks["IN3_availability"]["positive_lp_fraction"] is False
    missing = build_in3_features(_layers())
    assert float(missing.per_element[0, IN3_NAMES.index("L_I_over_L_D")]) == 0.0
    assert missing.masks["IN3_availability"]["L_I_over_L_D"] is False


def test_b1_positive_lp_is_always_disabled():
    layers = _layers()
    block = build_in3_features(
        layers,
        loss_stats={"L_D": 1.0, "L_I": 0.2, "positive_lp_fraction": 0.9},
        batch_stats={"positive_lp_fraction": 0.8},
        per_sample_loss=torch.tensor([1.0, 2.0], dtype=torch.float64),
    )
    assert float(block.per_element[0, IN3_NAMES.index("positive_lp_fraction")]) == 0.0
    assert block.masks["IN3_availability"]["positive_lp_fraction"] is False


def test_b2_per_sample_loss_requires_one_dimension():
    try:
        build_in3_features(
            _layers(),
            per_sample_loss=torch.tensor([[1.0], [2.0]], dtype=torch.float64),
        )
    except ValueError as exc:
        assert "one-dimensional" in str(exc)
    else:
        raise AssertionError("expected ValueError for non-1D per_sample_loss")


def test_b2_finite_sample_statistics_and_population_std():
    block = build_in3_features(
        _layers(),
        per_sample_loss=torch.tensor(
            [1.0, float("nan"), 3.0, float("inf")], dtype=torch.float64
        ),
    )
    assert abs(float(block.per_element[0, IN3_NAMES.index("per_sample_loss_mean")]) - 2.0) < 1e-12
    assert abs(float(block.per_element[0, IN3_NAMES.index("per_sample_loss_std")]) - 1.0) < 1e-12
    assert block.masks["IN3_availability"]["per_sample_loss_mean"] is True


def test_b2_all_invalid_samples_are_zero_and_do_not_fallback():
    block = build_in3_features(
        _layers(),
        batch_stats={
            "per_sample_loss_mean": 5.0,
            "per_sample_loss_std": 2.0,
            "per_sample_loss_q10": 1.0,
            "per_sample_loss_q90": 9.0,
        },
        per_sample_loss=torch.tensor(
            [float("nan"), float("inf")], dtype=torch.float64
        ),
    )
    for name in [
        "per_sample_loss_mean",
        "per_sample_loss_std",
        "per_sample_loss_q10",
        "per_sample_loss_q90",
    ]:
        assert float(block.per_element[0, IN3_NAMES.index(name)]) == 0.0
        assert block.masks["IN3_availability"][name] is False


def test_b3_single_sample_quantiles_and_linear_interpolation():
    single = build_in3_features(
        _layers(),
        per_sample_loss=torch.tensor([7.0], dtype=torch.float64),
    )
    assert float(single.per_element[0, IN3_NAMES.index("per_sample_loss_q10")]) == 7.0
    assert float(single.per_element[0, IN3_NAMES.index("per_sample_loss_q90")]) == 7.0
    multi = build_in3_features(
        _layers(),
        per_sample_loss=torch.tensor([1.0, 3.0], dtype=torch.float64),
    )
    assert abs(float(multi.per_element[0, IN3_NAMES.index("per_sample_loss_q10")]) - 1.2) < 1e-12
    assert abs(float(multi.per_element[0, IN3_NAMES.index("per_sample_loss_q90")]) - 2.8) < 1e-12


def test_b4_ratio_uses_abs_and_rejects_precomputed_value():
    negative = build_in3_features(
        _layers(),
        loss_stats={"L_D": -2.0, "L_I": 0.5},
    )
    assert abs(float(negative.per_element[0, IN3_NAMES.index("L_I_over_L_D")]) - 0.25) < 1e-12
    assert negative.masks["IN3_availability"]["L_I_over_L_D"] is True
    precomputed = build_in3_features(
        _layers(),
        loss_stats={"L_I_over_L_D": 99.0},
    )
    assert float(precomputed.per_element[0, IN3_NAMES.index("L_I_over_L_D")]) == 0.0
    assert precomputed.masks["IN3_availability"]["L_I_over_L_D"] is False


def test_b4_ratio_near_zero_and_nonfinite_are_invalid():
    near_zero = build_in3_features(
        _layers(),
        loss_stats={"L_D": 1e-13, "L_I": 1.0},
    )
    assert float(near_zero.per_element[0, IN3_NAMES.index("L_I_over_L_D")]) == 0.0
    assert near_zero.masks["IN3_availability"]["L_I_over_L_D"] is False
    nonfinite = build_in3_features(
        _layers(),
        loss_stats={"L_D": float("nan"), "L_I": 1.0},
    )
    assert float(nonfinite.per_element[0, IN3_NAMES.index("L_I_over_L_D")]) == 0.0
    assert nonfinite.masks["IN3_availability"]["L_I_over_L_D"] is False


def test_b4_does_not_mix_loss_and_batch_sources():
    mixed = build_in3_features(
        _layers(),
        loss_stats={"L_D": 2.0},
        batch_stats={"L_I": 1.0},
    )
    assert float(mixed.per_element[0, IN3_NAMES.index("L_I_over_L_D")]) == 0.0
    assert mixed.masks["IN3_availability"]["L_I_over_L_D"] is False
    assert mixed.masks["IN3_availability"]["L_D"] is False
    assert mixed.masks["IN3_availability"]["L_I"] is False
    same_batch = build_in3_features(
        _layers(),
        loss_stats={"L_D": 2.0},
        batch_stats={"L_D": 3.0, "L_I": 1.0},
    )
    assert abs(float(same_batch.per_element[0, IN3_NAMES.index("L_I_over_L_D")]) - (1.0 / 3.0)) < 1e-12


def test_b5_ema_appended_at_end_of_in2_global_features():
    assert IN2_NAMES.index("EMA_conf") == IN2_NAMES.index("mask_rho_perp") + 1
    assert IN2_NAMES.index("EMA_cos") == IN2_NAMES.index("EMA_conf") + 1
    assert IN2_NAMES.index("cos_l") == IN2_NAMES.index("EMA_cos") + 1



def test_in4_uses_adam_eps_and_bias_corrected_moments():
    layers = _layers()
    eps = 1e-3
    baseline = compute_baseline_directions(layers, eps=eps)
    block = build_in4_features(layers, baseline)
    idx_sat = IN4_NAMES.index("sat")
    idx_v_infl = IN4_NAMES.index("v_infl")
    idx_m_over_v = IN4_NAMES.index("m_over_v")
    idx_trust = IN4_NAMES.index("trust_ratio")
    g_clip = baseline.g_clip[0]
    v_hat = baseline.v_hat[0]
    mask_sat = torch.abs(g_clip) > 1e-12
    expected_sat = torch.sqrt(v_hat[mask_sat]) / (torch.abs(g_clip[mask_sat]) + eps)
    assert torch.allclose(block.per_element[:2, idx_sat][mask_sat], expected_sat)
    expected_v_infl = v_hat[mask_sat] / (g_clip[mask_sat] ** 2 + eps ** 2)
    assert torch.allclose(block.per_element[:2, idx_v_infl][mask_sat], expected_v_infl)
    expected_m_over_v = torch.linalg.vector_norm(torch.cat(baseline.m_hat)) / (
        torch.linalg.vector_norm(torch.sqrt(torch.clamp(torch.cat(baseline.v_hat), min=0.0))) + eps
    )
    assert abs(float(block.per_element[0, idx_m_over_v]) - float(expected_m_over_v)) < 1e-12
    expected_trust = torch.linalg.vector_norm(torch.cat(baseline.u_base)) / (
        torch.linalg.vector_norm(torch.cat(baseline.g_clip)) + 1e-12
    )
    assert abs(float(block.per_element[0, idx_trust]) - float(expected_trust)) < 1e-12


def test_in4_zero_gradient_cos_is_finite():
    layers = [
        LayerInput(
            name="blocks.0",
            gD=torch.zeros(2, dtype=torch.float64),
            gI=torch.zeros(2, dtype=torch.float64),
            m=torch.tensor([0.1, 0.2], dtype=torch.float64),
            v=torch.tensor([0.01, 0.02], dtype=torch.float64),
            theta=torch.tensor([0.3, 0.4], dtype=torch.float64),
            step=1,
        )
    ]
    baseline = compute_baseline_directions(layers)
    block = build_in4_features(layers, baseline)
    assert torch.isfinite(block.per_element).all()
    assert float(block.per_element[0, IN4_NAMES.index("cos_gD_u")]) == 0.0


def test_in4_rejects_vector_step_contract():
    layers = _layers()
    layers[0].step = torch.tensor([1, 2], dtype=torch.float64)
    try:
        compute_baseline_directions(layers)
    except ValueError as exc:
        assert "scalar" in str(exc) or "step" in str(exc)
    else:
        raise AssertionError("expected ValueError for non-scalar step")


def test_in5_uses_parameter_epsilon_for_displacement_and_zero_cos_is_finite():
    layers = _layers()
    state = HistoryState(
        prev_delta_theta=torch.tensor([1e-8, 1e-8], dtype=torch.float64),
        prev_delta_g=torch.tensor([1e-8, 1e-8], dtype=torch.float64),
        prev_gD=torch.tensor([1.0, 0.0], dtype=torch.float64),
        prev_gI=torch.tensor([0.0, 1.0], dtype=torch.float64),
    )
    block = build_in5_features(
        layers,
        history_state=state,
        thresholds=FeatureThresholds(eps_theta_abs=1e-6),
    )
    assert block.masks["displacement_mask"] == 0.0
    assert torch.isfinite(block.per_element).all()
    zero_layers = [
        LayerInput(
            name="blocks.0",
            gD=torch.zeros(2, dtype=torch.float64),
            gI=torch.zeros(2, dtype=torch.float64),
        )
    ]
    zero_block = build_in5_features(zero_layers, history_state=state)
    assert torch.isfinite(zero_block.per_element).all()


def test_history_update_tracks_previous_and_skips_fake_displacement():
    state = HistoryState()
    gD = torch.tensor([1.0, 0.0], dtype=torch.float64)
    gI = torch.tensor([0.0, 1.0], dtype=torch.float64)
    predicted = torch.tensor([0.2, 0.1], dtype=torch.float64)
    actual = torch.tensor([0.01, 0.02], dtype=torch.float64)
    new_state = update_history_state(
        state,
        gD,
        gI,
        predicted_delta_g=predicted,
        actual_delta_theta=actual,
        step_skipped=False,
    )
    assert state.prev_gD is None
    assert torch.equal(new_state.prev_gD, gD)
    assert torch.equal(new_state.prev_gI, gI)
    assert torch.equal(new_state.prev_delta_g, predicted)
    assert torch.equal(new_state.prev_delta_theta, actual)
    assert new_state.prev_step_skipped is False
    skipped = update_history_state(
        state,
        gD,
        gI,
        predicted_delta_g=predicted,
        actual_delta_theta=actual,
        step_skipped=True,
    )
    assert torch.equal(skipped.prev_delta_g, predicted)
    assert skipped.prev_delta_theta is None
    assert skipped.prev_step_skipped is True


def test_f16_normal_update_with_prediction():
    state = HistoryState()
    gD = torch.tensor([1.0, 0.0], dtype=torch.float64)
    gI = torch.tensor([0.0, 1.0], dtype=torch.float64)
    predicted = torch.tensor([0.2, 0.1], dtype=torch.float64)
    actual = torch.tensor([0.01, 0.02], dtype=torch.float64)
    new_state = update_history_state(
        state,
        gD,
        gI,
        predicted_delta_g=predicted,
        actual_delta_theta=actual,
        step_skipped=False,
    )
    assert torch.equal(new_state.prev_gD, gD)
    assert torch.equal(new_state.prev_gI, gI)
    assert torch.equal(new_state.prev_delta_g, predicted)
    assert torch.equal(new_state.prev_delta_theta, actual)
    assert new_state.prev_step_skipped is False


def test_f16_skip_with_prediction_retains_prediction_only():
    state = HistoryState()
    gD = torch.tensor([1.0, 0.0], dtype=torch.float64)
    gI = torch.tensor([0.0, 1.0], dtype=torch.float64)
    predicted = torch.tensor([0.2, 0.1], dtype=torch.float64)
    bogus_theta = torch.tensor([0.01, 0.02], dtype=torch.float64)
    new_state = update_history_state(
        state,
        gD,
        gI,
        predicted_delta_g=predicted,
        actual_delta_theta=bogus_theta,
        step_skipped=True,
    )
    assert torch.equal(new_state.prev_delta_g, predicted)
    assert new_state.prev_delta_theta is None
    assert new_state.prev_step_skipped is True


def test_f16_normal_update_without_prediction():
    state = HistoryState()
    gD = torch.tensor([1.0, 0.0], dtype=torch.float64)
    gI = torch.tensor([0.0, 1.0], dtype=torch.float64)
    actual = torch.tensor([0.01, 0.02], dtype=torch.float64)
    new_state = update_history_state(
        state,
        gD,
        gI,
        actual_delta_theta=actual,
        step_skipped=False,
    )
    assert new_state.prev_delta_g is None
    assert torch.equal(new_state.prev_delta_theta, actual)
    assert new_state.prev_step_skipped is False


def test_f16_skip_without_prediction():
    state = HistoryState()
    gD = torch.tensor([1.0, 0.0], dtype=torch.float64)
    gI = torch.tensor([0.0, 1.0], dtype=torch.float64)
    new_state = update_history_state(state, gD, gI, step_skipped=True)
    assert new_state.prev_delta_g is None
    assert new_state.prev_delta_theta is None
    assert new_state.prev_step_skipped is True


def test_f16_three_step_chain():
    g1 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    g2 = torch.tensor([0.0, 1.0], dtype=torch.float64)
    g3 = torch.tensor([1.0, 1.0], dtype=torch.float64)
    predicted1 = torch.tensor([0.2, 0.1], dtype=torch.float64)
    predicted2 = torch.tensor([0.3, -0.1], dtype=torch.float64)
    theta1 = torch.tensor([0.01, 0.02], dtype=torch.float64)
    theta3 = torch.tensor([0.03, 0.04], dtype=torch.float64)
    s0 = HistoryState()
    s1 = update_history_state(
        s0, g1, g1, predicted_delta_g=predicted1, actual_delta_theta=theta1
    )
    s2 = update_history_state(
        s1, g2, g2, predicted_delta_g=predicted2, step_skipped=True
    )
    s3 = update_history_state(
        s2, g3, g3, predicted_delta_g=None, actual_delta_theta=theta3
    )
    assert torch.equal(s1.prev_gD, g1)
    assert torch.equal(s1.prev_delta_g, predicted1)
    assert torch.equal(s1.prev_delta_theta, theta1)
    assert s1.prev_step_skipped is False
    assert torch.equal(s2.prev_gD, g2)
    assert torch.equal(s2.prev_delta_g, predicted2)
    assert s2.prev_delta_theta is None
    assert s2.prev_step_skipped is True
    assert torch.equal(s3.prev_gD, g3)
    assert s3.prev_delta_g is None
    assert torch.equal(s3.prev_delta_theta, theta3)
    assert s3.prev_step_skipped is False


def test_f16_skip_reaches_in5_and_history_state_wins():
    layers = _layers()
    state = HistoryState(
        prev_gD=torch.tensor([1.0, 0.0], dtype=torch.float64),
        prev_gI=torch.tensor([0.0, 1.0], dtype=torch.float64),
        prev_step_skipped=True,
    )
    block = build_in5_features(
        layers,
        history_state=state,
        prev_flags={"step_skipped": False},
    )
    assert float(block.per_element[0, IN5_NAMES.index("previous_skip_flag")]) == 1.0


def test_f16_original_state_not_mutated():
    state = HistoryState(
        ema_norm_D=0.3,
        ema_norm_I=0.4,
        ema_cos=0.5,
        ema_conf=0.6,
        window_norm_D=[0.3],
        window_norm_I=[0.4],
        window_cos=[0.5],
        prev_gD=torch.tensor([1.0, 0.0], dtype=torch.float64),
        prev_gI=torch.tensor([0.0, 1.0], dtype=torch.float64),
        prev_delta_g=torch.tensor([0.2, 0.1], dtype=torch.float64),
        prev_delta_theta=torch.tensor([0.01, 0.02], dtype=torch.float64),
        prev_step_skipped=False,
        ema_observations=3,
    )
    before = (
        state.ema_norm_D,
        list(state.window_norm_D),
        state.prev_gD.clone(),
        state.prev_delta_g.clone(),
        state.prev_step_skipped,
        state.ema_observations,
    )
    update_history_state(
        state,
        torch.tensor([1.0, 1.0], dtype=torch.float64),
        torch.tensor([1.0, 1.0], dtype=torch.float64),
        predicted_delta_g=torch.tensor([0.9, 0.9], dtype=torch.float64),
        actual_delta_theta=torch.tensor([0.9, 0.9], dtype=torch.float64),
        step_skipped=True,
    )
    assert state.ema_norm_D == before[0]
    assert state.window_norm_D == before[1]
    assert torch.equal(state.prev_gD, before[2])
    assert torch.equal(state.prev_delta_g, before[3])
    assert state.prev_step_skipped == before[4]
    assert state.ema_observations == before[5]


def test_f6_valid_observations_with_different_norm_scales_update_ema():
    state = HistoryState(ema_cos=0.1, ema_conf=0.2, ema_observations=2)
    gD = torch.tensor([1.0, 1.0], dtype=torch.float64)
    gI = torch.tensor([0.01, 0.01], dtype=torch.float64)
    new_state = update_history_state(state, gD, gI)
    assert new_state.ema_observations == 3
    assert new_state.ema_norm_D > state.ema_norm_D
    assert abs(new_state.ema_cos - (0.99 * state.ema_cos + 0.01 * 1.0)) < 1e-12
    assert abs(new_state.ema_conf - (0.99 * state.ema_conf + 0.01 * 0.0)) < 1e-12
    assert len(new_state.window_norm_D) == 1
    assert len(new_state.window_cos) == 1


def _assert_ema_unchanged(state, new_state):
    assert new_state.ema_norm_D == state.ema_norm_D
    assert new_state.ema_norm_I == state.ema_norm_I
    assert new_state.ema_cos == state.ema_cos
    assert new_state.ema_conf == state.ema_conf
    assert new_state.ema_observations == state.ema_observations
    assert new_state.window_norm_D == state.window_norm_D
    assert new_state.window_norm_I == state.window_norm_I
    assert new_state.window_cos == state.window_cos


def test_f6_invalid_zero_norm_and_nonfinite_do_not_update_ema():
    state = HistoryState(
        ema_norm_D=0.3,
        ema_norm_I=0.4,
        ema_cos=0.1,
        ema_conf=0.2,
        window_norm_D=[0.3],
        window_norm_I=[0.4],
        window_cos=[0.1],
        ema_observations=1,
    )
    gD = torch.tensor([1.0, 0.0], dtype=torch.float64)
    gI = torch.tensor([0.0, 1.0], dtype=torch.float64)
    invalids = [
        (torch.zeros(2, dtype=torch.float64), gI),
        (gD, torch.zeros(2, dtype=torch.float64)),
        (torch.tensor([float("nan"), 1.0], dtype=torch.float64), gI),
        (gD, torch.tensor([float("nan"), 1.0], dtype=torch.float64)),
        (torch.tensor([float("inf"), 1.0], dtype=torch.float64), gI),
        (gD, torch.tensor([float("inf"), 1.0], dtype=torch.float64)),
    ]
    for bad_gD, bad_gI in invalids:
        new_state = update_history_state(state, bad_gD, bad_gI)
        _assert_ema_unchanged(state, new_state)
        assert torch.equal(
            torch.nan_to_num(new_state.prev_gD, nan=0.0),
            torch.nan_to_num(bad_gD, nan=0.0),
        )
        assert torch.equal(
            torch.nan_to_num(new_state.prev_gI, nan=0.0),
            torch.nan_to_num(bad_gI, nan=0.0),
        )


def test_f6_invalid_then_valid_recovers_from_previous_ema_and_window():
    state = HistoryState(
        ema_norm_D=0.3,
        ema_norm_I=0.4,
        ema_cos=0.1,
        ema_conf=0.2,
        window_norm_D=[0.3],
        window_norm_I=[0.4],
        window_cos=[0.1],
        ema_observations=1,
    )
    invalid = update_history_state(
        state,
        torch.zeros(2, dtype=torch.float64),
        torch.tensor([1.0, 1.0], dtype=torch.float64),
    )
    _assert_ema_unchanged(state, invalid)
    assert invalid.prev_gD is not None
    gD = torch.tensor([1.0, 0.0], dtype=torch.float64)
    gI = torch.tensor([0.0, 1.0], dtype=torch.float64)
    recovered = update_history_state(invalid, gD, gI)
    assert recovered.ema_observations == 2
    cos = 0.0
    assert abs(recovered.ema_cos - (0.99 * state.ema_cos + 0.01 * cos)) < 1e-12
    assert abs(recovered.ema_conf - (0.99 * state.ema_conf + 0.01 * 0.0)) < 1e-12
    assert len(recovered.window_norm_D) == 2
    assert len(recovered.window_cos) == 2


def test_f6_in2_reads_ema_before_current_update():
    state = HistoryState(ema_cos=-0.2, ema_conf=0.3, ema_observations=1)
    layers = _layers()
    before = build_in2_features(layers, history_state=state)
    update_history_state(
        state,
        torch.tensor([1.0, 0.0], dtype=torch.float64),
        torch.tensor([0.0, 1.0], dtype=torch.float64),
    )
    after = build_in2_features(layers, history_state=state)
    assert torch.equal(before.per_element, after.per_element)


def test_gradient_pair_validity_keeps_d_and_i_independent():
    thresholds = FeatureThresholds()
    cases = [
        (
            torch.tensor([float("nan"), 0.0], dtype=torch.float64),
            torch.tensor([1.0, 0.0], dtype=torch.float64),
        ),
        (
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            torch.tensor([float("nan"), 0.0], dtype=torch.float64),
        ),
    ]
    for gD, gI in cases:
        _, _, _, defined_D, defined_I = _gradient_pair_validity(gD, gI, thresholds)
        assert defined_D != defined_I
        assert _ema_observation_is_valid(gD, gI, thresholds) is False
        layers = [LayerInput(name="blocks.0", gD=gD, gI=gI)]
        base = build_base_features(
            layers, s_ref_D=1.0, s_ref_I=1.0, progress=0.0, lr_ratio=1.0
        )
        assert base.masks["mask_global_D"] is defined_D
        assert base.masks["mask_global_I"] is defined_I


def test_history_snapshots_do_not_alias_inputs():
    state = HistoryState()
    gD = torch.tensor([1.0, 0.0], dtype=torch.float64)
    gI = torch.tensor([0.0, 1.0], dtype=torch.float64)
    predicted = torch.tensor([0.2, 0.1], dtype=torch.float64)
    actual = torch.tensor([0.01, 0.02], dtype=torch.float64)
    new_state = update_history_state(
        state,
        gD,
        gI,
        predicted_delta_g=predicted,
        actual_delta_theta=actual,
        step_skipped=False,
    )
    expected = (
        gD.clone(),
        gI.clone(),
        predicted.clone(),
        actual.clone(),
    )
    gD[0] = 99.0
    gI[0] = 99.0
    predicted[0] = 99.0
    actual[0] = 99.0
    assert torch.equal(new_state.prev_gD, expected[0])
    assert torch.equal(new_state.prev_gI, expected[1])
    assert torch.equal(new_state.prev_delta_g, expected[2])
    assert torch.equal(new_state.prev_delta_theta, expected[3])
    assert state.prev_gD is None
    assert state.prev_delta_g is None
    assert state.prev_delta_theta is None

