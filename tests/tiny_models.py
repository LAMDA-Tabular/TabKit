"""Small, local inputs and models for tests that run without network access."""

import numpy as np
import pandas as pd


class Member:
    """Return fixed predictions and count how often an ensemble uses this member."""

    def __init__(self, values, classes=None):
        self.values = values
        self.classes_ = classes
        self.calls = 0

    def predict(self, X):
        self.calls += 1
        return self.values

    predict_proba = predict


def mixed_table(task):
    rng = np.random.default_rng(47)
    a = rng.normal(size=34)
    b = rng.normal(size=34)
    category = pd.Categorical(np.resize(["a", "b", "c"], 34).astype(object))
    X = pd.DataFrame({"a": a.copy(), "b": b.copy(), "category": category, "constant": 1.0})
    X.loc[1, "a"] = np.nan
    X.loc[3, "category"] = None
    X.loc[31, "b"] = np.nan
    query = X.iloc[30:].copy()
    query["category"] = pd.Categorical(["unseen", "a", None, "b"])
    if task == "classification":
        y = np.asarray(["omega", "alpha", "delta"])[(a[:30] > 0).astype(int) + (b[:30] > 0)]
    else:
        y = 15.0 * a[:30] - b[:30] + 2.0
    return X.iloc[:30].copy(), y, query


def save_lightpfn_checkpoint(model, directory):
    """Build a small fixture in the upstream two-file format."""
    import json
    from dataclasses import asdict
    from safetensors.torch import save_file

    state = {key: val.detach().contiguous().clone() for key, val in model.state_dict().items()}
    save_file(state, directory / "model.safetensors")
    (directory / "config.json").write_text(json.dumps(asdict(model.cfg)))


def small_kumo_architecture(**options):
    return dict(
        cell_channels=32, icl_channels=64, num_embedding_layers=1, num_icl_layers=1,
    ) | options


def task_factory(task):
    """Select a native task head without loading model packages at test collection."""
    import tabkit as tk

    return {
        "classification": tk.AutoModelForTabClassification,
        "regression": tk.AutoModelForTabRegression,
    }[task]


def small_kumo_head(task="classification"):
    """Build a trainable head without depending on the pretraining example's size."""
    import torch
    import tabkit as tk

    config = tk.KumoConfig(task=task, **small_kumo_architecture())
    factory = task_factory(task)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return factory.from_config(config)


def small_tabfm_architecture(**options):
    return dict(
        channels=8, num_icl_layers=2, num_embedding_layers=1,
        num_inducing_points=4, num_readout_tokens=2, num_icl_heads=2,
        num_embedding_row_heads=2, num_embedding_col_heads=2,
    ) | options


def small_lightpfn_architecture():
    return dict(
        col_dim=32, n_cls=2, icl_blocks=2, icl_heads=4, icl_kv_heads_test=1,
        col_blocks=1, row_blocks=1, n_inducing=4, n_thinking=2,
    )


def small_icl_architecture(**options):
    return dict(
        embed_dim=32, col_num_blocks=1, row_num_blocks=1, icl_num_blocks=2,
        col_nhead=4, row_nhead=4, icl_nhead=4, row_num_cls=2, col_num_inds=4,
    ) | options


def small_inpriora_architecture(**options):
    return dict(
        embed_dim=16, column_blocks=1, row_blocks=1, icl_blocks=1,
        column_heads=2, row_heads=2, icl_heads=2, row_cls_tokens=2,
        column_inducing_points=4,
    ) | options


def small_seldon_architecture(task="classification"):
    block = {"num_blocks": 2, "nhead": 2, "bias_free_ln": True}
    width = {"max_classes": 4} if task == "classification" else {"num_quantiles": 9}
    return dict(
        embed_dim=16, use_rmsnorm=True, head={"task": task, **width},
        col=block, row={**block, "num_cls": 2}, icl=block, num_inducing_points=4,
        num_frequencies=4, icl_channels=32, num_icl_key_value_heads_for_query=1,
    )


def small_tabpfn3_architecture(**options):
    return dict(
        embed_dim=16,
        dist_embed_num_blocks=1,
        dist_embed_num_heads=2,
        dist_embed_num_inducing_points=4,
        feat_agg_num_blocks=1,
        feat_agg_num_heads=2,
        feat_agg_num_cls_tokens=2,
        nlayers=8,
        icl_num_heads=4,
        max_num_classes=8,
        num_buckets=32,
        decoder_num_heads=2,
        decoder_head_dim=8,
    ) | options


def small_nori_architecture(name):
    """Use Nori's required width and depth with a minimal linear cell encoder."""
    width, layers = (128, 16) if name == "Nori" else (224, 28)
    return {
        "embed_dim": width,
        "nlayers": layers,
        "nhead": 4,
        "hid_dim": width,
        "features_per_group": 1,
        "dropout": 0.0,
        "recompute_attn": False,
        "preprocess_config_x": {
            "num_features": 1,
            "nan_handling_enabled": True,
            "normalize_on_train_only": True,
            "normalize_x": True,
            "remove_outliers": False,
            "normalize_by_used_features": False,
        },
        "encoder_config_x": {
            "num_features": 1,
            "embedding_size": width,
            "mask_embedding_size": width,
            "encoder_use_bias": True,
        },
        "encoder_config_y": {
            "num_inputs": 1,
            "embedding_size": width,
            "nan_handling_y_encoder": True,
            "max_num_classes": 10,
        },
        "decoder_config": {"num_classes": 10, "num_reg_quantiles": 9},
    }


def small_config(name, task="classification"):
    """Native constructor options for each catalog variant in the training tests."""
    if name.startswith("TabDPT"):
        return {}
    if name == "TabAbax":
        return {"network": small_icl_architecture(num_quantiles=9)}
    if name == "TabH2O":
        return {
            "network": small_icl_architecture(
                max_classes=5,
                num_quantiles=9,
                ff_factor=2,
                col_feature_group_size=3,
            )
        }
    if name == "TabSil-1.5":
        from tabkit.models.tabsil_v1_5.configuration_tabsil_v1_5 import NetworkConfig

        return {"network": vars(NetworkConfig.tiny())}
    if name == "SAP-RPT-OSS":
        return {"size": "tiny"}
    if name == "Causilo":
        return {
            "network": {
                "task": task,
                "width": 16,
                "expansion": 2,
                "group_size": 3,
                "frequencies": 4,
                "column_latents": 4,
                "column_heads": 2,
                "column_depths": [1, 1],
                "row_heads": 2,
                "row_latents": 2,
                "row_depths": [1, 1],
                "prediction_heads": 2,
                "prediction_depth": 2,
                "outputs": 10,
            }
        }
    if name == "EXAONE-Tabular-1.5":
        return {
            "width": 16, "heads": 2, "depth": 2, "summaries": 4, "frequencies": 4,
            "context_heads": 2, "context_depth": 2, "column_tokens": 2, "row_tokens": 2,
            "quantiles": 9,
        }
    if name == "EXAONE-Tabular":
        return {
            "width": 32,
            "head_count": 2,
            "block_count": 2,
            "feedforward_widths": 48,
            "feature_summary_count": 4,
            "item_summary_count": 2,
            "quantile_count": 9,
            "decoder_hidden_width": 32,
        }
    if name == "FTFM":
        return {"dim": 16, "num_heads": 2, "num_layers": 2}
    if name == "LightPFN":
        network = small_lightpfn_architecture()
        if task == "regression":
            network["head"] = "quantiles"
        return {"network": network}
    if name == "LimiX-2-1016":
        return {
            "width": 16,
            "heads": 2,
            "layers": 2,
            "target_tokens": 2,
            "ffn_width": 32,
            "bins": 16,
        }
    if name in ("Nori", "Nori-30M"):
        return {"architecture": small_nori_architecture(name)}
    if name == "OrionMSP":
        return {
            "architecture": small_icl_architecture(
                perc_num_latents=8, perc_layers=1, num_memory_heads=2
            )
        }
    if name == "TabFM":
        return small_tabfm_architecture()
    if name == "TabSwift":
        return {"architecture": {"embed_dim": 16, "icl_num_blocks": 2, "register_tokens": 2}}
    if name == "Xiaomi-TabLDM":
        return {
            "architecture": small_icl_architecture(
                embed_dim=16,
                row_num_blocks=2,
                icl_num_blocks=4,
                num_quantiles=9,
            )
        }
    if name == "TabPFN-3":
        return {
            "architecture": small_tabpfn3_architecture(
                max_num_classes=4 if task == "classification" else 0,
                nlayers=2,
                icl_num_kv_heads_test=1,
            )
        }
    if name in ("TabPFN-3.5", "TabPFN-3.5-Fast"):
        return {"architecture": small_tabpfn3_architecture()}
    if name in ("Seldon", "Seldon-Mini"):
        return {"architecture": small_seldon_architecture(task)}
    if name in ("Lattice-1.1-Small", "Lattice-1.1-Tiny"):
        return {"cell_channels": 16, "num_inducing_points": 8, "num_icl_layers": 2}
    if name in ("Lattice", "Lattice-tiny"):
        return {"architecture": small_icl_architecture()}
    if name == "Causilo-1.5":
        classes = 10 if task == "classification" else 0
        return {
            "network": {"width": 16, "column_depth": 1, "prediction_depth": 1, "max_classes": classes}
        }
    if name == "LightPFN-2":
        return {
            "network": {
                "col_dim": 16,
                "col_blocks": 1,
                "row_blocks": 1,
                "row_refine_rounds": 1,
                "icl_blocks": 2,
                "icl_hybrid_layers": (0,),
                "icl_drop_blocks": 0,
                "icl_n_latents": 4,
                "n_inducing": 4,
                "n_thinking": 2,
            }
        }
    if name in ("RealTabPFN-2.5", "TabPFN-2.6"):
        return {"nlayers": 1, "emsize": 48, "nhead": 3, "num_buckets": 64, "num_thinking_rows": 2}
    if name == "TabPFNv2":
        return {"nlayers": 1, "emsize": 32, "nhead": 4, "num_buckets": 64}
    if name == "Inpriora":
        return {"architecture": small_inpriora_architecture()}
    if name == "FirePFN":
        return dict(cell_channels=16, num_embedding_layers=2, num_inducing_points=4, head_dim=8, hidden_size=16)
    if name == "RefineICLV2":
        return small_kumo_architecture(icl_channels=128, num_embedding_layers=2, num_icl_layers=2)
    if name.startswith("Kumo-Tabular"):
        return small_kumo_architecture()
    if name in ("TabICL", "TabICLv2"):
        return {"architecture": small_icl_architecture(icl_num_blocks=1, col_num_inds=8)}
    raise ValueError(f"Add a small training configuration for {name}")
