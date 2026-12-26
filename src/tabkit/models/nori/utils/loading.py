from __future__ import annotations

from ..layers.transformer import FeaturesTransformer


_ATTENTION_SCALE_DEFAULTS = {
    "use_logn_attention": False,
    "use_learnable_attn_temperature": False,
    "attn_n_ref": 1024.0,
}


def build_model(config: dict):
    """Reconstruct the network from the published checkpoint architecture."""
    attn_scale = {k: config.get(k, v) for k, v in _ATTENTION_SCALE_DEFAULTS.items()}
    use_qassmax = bool(config.get("use_qassmax", False))
    # These training options change the architecture of the released checkpoints.
    unsupported = (
        "feature_group_circular", "use_column_deepset", "use_conditional_landmarks", "mlp_use_residual",
    )
    enabled_unsupported_options = [key for key in unsupported if config.get(key)]
    if config.get("use_conditional_landmarks") is None and int(config.get("conditional_landmark_embedding_dim", 0)):
        enabled_unsupported_options.append("conditional_landmark_embedding_dim")
    if config.get("task_type", "reg") != "reg":
        enabled_unsupported_options.append("task_type")
    if enabled_unsupported_options:
        raise ValueError(
            f"Checkpoint config enables options this release does not support: {enabled_unsupported_options}"
        )
    # Model v3 tokenizes each cell as RBF plus prompt-quantile PLE channels. The bin count must
    # agree between the preprocessing step (which builds the quantile edges) and the X encoder.
    preprocess_config_x = dict(config["preprocess_config_x"])
    encoder_config_x = dict(config["encoder_config_x"])
    legacy_ple_bins = int(encoder_config_x.get("prompt_quantile_ple_bins", 0))
    preprocess_ple_bins = int(preprocess_config_x.get("prompt_quantile_ple_bins", 0))
    if legacy_ple_bins != preprocess_ple_bins:
        raise ValueError("prompt-quantile PLE config must match between preprocessing and X encoder")
    use_prompt_quantile_ple = bool(config.get("use_prompt_quantile_ple", legacy_ple_bins > 0))
    configured_ple_bins = int(
        config.get(
            "prompt_quantile_ple_bins",
            legacy_ple_bins if legacy_ple_bins > 0 else 32,
        )
    )
    effective_ple_bins = configured_ple_bins if use_prompt_quantile_ple else 0
    preprocess_config_x["prompt_quantile_ple_bins"] = effective_ple_bins
    encoder_config_x["prompt_quantile_ple_bins"] = effective_ple_bins
    model = FeaturesTransformer(
        preprocess_config_x=preprocess_config_x,
        encoder_config_x=encoder_config_x,
        encoder_config_y=config["encoder_config_y"],
        decoder_config=config["decoder_config"],
        feature_positional_embedding_type=config.get("feature_positional_embedding_type", "subortho"),
        feature_positional_embedding_num_slots=config.get("feature_positional_embedding_num_slots", 1000),
        nlayers=config["nlayers"],
        nhead=config["nhead"],
        embed_dim=config["embed_dim"],
        hid_dim=config["hid_dim"],
        mask_prediction=config.get("mask_prediction", False),
        features_per_group=config["features_per_group"],
        dropout=config["dropout"],
        pre_norm=config.get("pre_norm", True),
        activation=config.get("activation", "gelu"),
        layer_norm_eps=config.get("layer_norm_eps", 1e-5),
        device=config.get("device", None),
        dtype=config.get("dtype", None),
        recompute_attn=config["recompute_attn"],
        layer_arch=config.get("layer_arch", "fmfmsm"),
        norm_type=config.get("norm_type", "layernorm"),
        deepnorm_alpha=config.get("deepnorm_alpha", None),
        self_share_all_kv_heads=config.get("self_share_all_kv_heads", False),
        cross_share_all_kv_heads=config.get("cross_share_all_kv_heads", True),
        seq_attn_isolated=config.get("seq_attn_isolated", False),
        seq_attn_serial=config.get("seq_attn_serial", False),
        use_qassmax=use_qassmax,
        qass_mode=config.get("qass_mode") if use_qassmax else None,
        use_target_aware_embedding=config.get("use_target_aware_embedding", False),
        use_column_specific_y_aware=config.get("use_column_specific_y_aware", False),
        use_logn_attention=bool(attn_scale["use_logn_attention"]),
        use_learnable_attn_temperature=bool(attn_scale["use_learnable_attn_temperature"]),
        attn_n_ref=float(attn_scale["attn_n_ref"]),
        # Legacy configs omit this flag and therefore retain the decoder. That
        # preserves their state-dict schema for strict checkpoint loading.
        omit_feature_decoder=bool(config.get("omit_feature_decoder", False)),
        two_phase_config=config.get("two_phase_config"),
    )
    return model


def get_stored_inference_config(checkpoint: dict, model_path) -> dict | None:
    """Return the inference config a checkpoint carries, or ``None`` when it has none.

    The stored form is ``{"name": <bundled filename it came from>, "members": [...]}``.
    Anything else under the ``inference_config`` key raises, so a malformed file fails at
    load time instead of silently falling back to a different ensemble.
    """
    stored = checkpoint.get("inference_config")
    if stored is None:
        return None
    if not isinstance(stored, dict) or not isinstance(stored.get("members"), list) or not stored["members"]:
        raise ValueError(
            f"{model_path}: 'inference_config' must be {{'name': ..., 'members': [non-empty list]}}, "
            f"got {type(stored).__name__}"
        )
    return {"name": str(stored.get("name", "unnamed")), "members": stored["members"]}
