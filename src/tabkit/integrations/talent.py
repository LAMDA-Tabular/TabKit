"""Run native table estimators through TALENT's fixed-split evaluation API."""

import numpy as np
from TALENT import METHOD_REGISTRY, Architecture, Hardware, MethodSpec, OutputType
from TALENT.model.methods.foundation_base import SklearnFoundationMethod

from tabkit.auto import AutoModel
from tabkit.inference.profiles import profile_defaults
from tabkit.nn._backends import FUSION_OPTIONS
from tabkit.processing_config import expand_processing


class TabKitMethod(SklearnFoundationMethod):
    """Keep TALENT's train-only preprocessing, label scaling and metric handling."""

    def construct_model(self, model_config=None, cat_indices=None):
        general = self.args.config.get("general", {})
        if "model_name" not in general:
            raise ValueError("Set config['general']['model_name'] to a TabKit model")
        name = general["model_name"]
        defaults = profile_defaults(name, benchmark=True)
        options = {key: defaults[key] for key in FUSION_OPTIONS if key in defaults}
        options.update(self.args.config.get("model", {}))
        if "member_options" in defaults:
            options = expand_processing(options)
            options["member_options"] = defaults["member_options"] | (options.get("member_options") or {})
        if options.get("cache_context", True) and "stream_from_cpu" not in options:
            options.setdefault("cache_device", defaults["cache_device"])
        if "n_estimators" in general:
            options["num_estimators"] = general["n_estimators"]
        self.model = AutoModel.from_name(
            name,
            task="regression" if self.is_regression else "classification",
            device=str(self.args.device),
            random_state=self.args.seed,
            **options,
        )

    def _fit_model(self, X, y):
        # TALENT concatenates numerical features and ordinal categorical IDs.
        self.model.fit(X, np.asarray(y).reshape(-1), categorical_columns=self.cat_indices)


def register_talent_method() -> str:
    """Register the adapter in this process without replacing another method."""
    spec = MethodSpec(
        name="tabkit",
        module=TabKitMethod.__module__,
        class_name=TabKitMethod.__name__,
        architecture=Architecture.DEEP,
        hardware=Hardware.GPU,
        output_type=OutputType.PROBABILITIES,
        cat_policy=("indices",),
        normalization="none",
        num_policy="none",
        supports_hpo=False,
        fit_role="context_setup",
        backend_distribution="tfmkit",
    )
    if METHOD_REGISTRY.setdefault(spec.name, spec) != spec:
        raise RuntimeError(f"TALENT already has a different method named {spec.name!r}")
    return spec.name
