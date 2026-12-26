from ...estimator import NativeTabEstimator


class SAPRPTOSSModel(NativeTabEstimator):
    model_name = "SAP-RPT-OSS"
    extra = "sap-rpt-oss"
    requirements = (
        "Authorized SAP/sap-rpt-1-oss checkpoint and the all-MiniLM-L6-v2 encoder",
    )
    config_keys = (
        "label_seed",
        "auto_bagging",
        "max_context_size",
        "drop_constant_columns",
        "text_encoder_path",
    )
    context_keys = ("max_query_rows",)

    def __init__(self, **options):
        if options.get("text_encoder_path") is not None:
            options["text_encoder_path"] = str(options["text_encoder_path"])
        super().__init__(**options)

    def _inference_options(self, *, fit_seed=None):
        options = super()._inference_options(fit_seed=fit_seed)
        if isinstance(options["random_state"], int):
            options["config_overrides"].setdefault("label_seed", options["random_state"])
        return options
