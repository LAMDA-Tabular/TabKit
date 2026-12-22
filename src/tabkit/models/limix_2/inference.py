"""Resolve the published LimiX-2-1016 checkpoint and translate its tensor names."""

from ...batching import ServingBatchSizing
from ...inference import InferencePreset
from ...weights import Checkpoint

FILENAME = "LimiX-2-1016.ckpt"
REVISION = "bbbf26c5316c6f2f7a994063447ab3deaedc8ec5"
checkpoint = Checkpoint(FILENAME, "stable-ai/LimiX-2-1016", REVISION)


def serving_batch_sizing(head, shape, classes, device):
    cfg = head.config
    return ServingBatchSizing.transformer(
        shape[0],
        cfg.num_estimators,
        elements_per_row=(shape[1] + cfg.target_tokens) * cfg.width,
        outputs=classes or cfg.bins,
    )


def preset():
    return InferencePreset(
        checkpoint=checkpoint,
        independent_queries=True,
        tensor_input="common",
        serving_batch_sizing=serving_batch_sizing,
        cache_devices=("device", "cpu", "cpu_members"),
        member_batch_size=1,
    )


def prediction_weights(state, task):
    """Select the active task's tensors. Missing or unrecognized weights fail strict loading."""
    classification = task == "classification"
    active, other = ("cls", "reg") if classification else ("reg", "cls")
    excluded = (
        "feature_decoder.",
        "feature_post_adapter.",
        f"{other}_y_encoder.",
        f"{other}_post_adapter.",
        f"{other}_y_decoder.",
    )
    shared = {
        "encoder_x.0.": "feature_embedding.",
        "feature_positional_embedding.": "position.",
        "add_task_info.token_type_embedding.": "task_embedding.",
        f"{active}_post_adapter.adapter.": "adapter.",
        f"{active}_post_adapter.layer_norm.": "adapter_norm.",
        f"{active}_y_decoder.": "decoder.",
        "cls_y_encoder.2.y_embedding.": "label_embedding.",
        "cls_y_encoder.2.y_mask.": "query_embedding.",
        "reg_y_encoder.0.none_embedding.": "query_embedding.",
        "reg_y_encoder.0.numeric_encoder.": "label_embedding.",
    }
    routes = {}
    for lane in ("x", "y"):
        prefix = f"sequence_attentions.0.{lane}_attention."
        routes[prefix + "out_proj."] = f"{lane}_row_out."
        routes[prefix + "softmax_scaling_mlp."] = f"{lane}_row."
        routes[prefix] = f"{lane}_row."
        routes[f"mlp.0.{lane}_ffn."] = f"{lane}_ffn."
    for original, local in (
        ("sample_x_q_", "x_feature.q_"),
        ("sample_all_k_", "x_feature.k_"),
        ("sample_all_v_", "x_feature.v_"),
        ("sample_x_softmax_scaling.", "x_feature."),
        ("sample_x_out_proj.", "x_feature_out."),
        ("yx_y_q_", "y_feature.q_"),
        ("yx_x_k_", "y_feature.k_"),
        ("yx_x_v_", "y_feature.v_"),
        ("yx_q_norm.", "y_feature.q_norm."),
        ("yx_k_norm.", "y_feature.k_norm."),
        ("yx_softmax_scaling.", "y_feature."),
        ("yx_out_proj.", "y_feature_out."),
    ):
        routes["feature_attentions.0." + original] = local
    converted = {}
    for key, value in state.items():
        if key.startswith(excluded) or key == "reg_log_widths":
            continue
        if key == "_reg_borders":
            if not classification:
                converted["borders"] = value
            continue
        prefix, mappings = "", shared
        if key.startswith("transformer_encoder.layers."):
            index, key = key.removeprefix("transformer_encoder.layers.").split(".", 1)
            prefix, mappings = f"layers.{index}.", routes
        for old, new in mappings.items():
            if key.startswith(old):
                converted[prefix + new + key[len(old) :]] = value
                break
        else:
            raise ValueError(f"Unrecognized LimiX-2 prediction weight {key!r}")
    return converted
