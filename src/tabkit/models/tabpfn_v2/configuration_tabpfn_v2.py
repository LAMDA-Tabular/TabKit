from dataclasses import dataclass

from .._tabpfn_shared.configuration import TabPFNProcessingConfig


@dataclass(frozen=True, kw_only=True)
class TabPFNV2Config(TabPFNProcessingConfig):
    architecture_fields = (
        "emsize", "nlayers", "nhead", "features_per_group", "max_num_classes", "num_buckets",
        "embedding_seed",
    )
    model_type = "tabpfn_v2"
    transform_names = TabPFNProcessingConfig.transform_names + (
        "quantile_uni_coarse", "quantile_uni", "quantile_norm", "safepower",
        "squashing_scaler_default",
    )
    member_choices = {
        **TabPFNProcessingConfig.member_choices,
        "feature_shuffle": {"random": "shuffle", "shift": "rotate", "none": None},
    }
    emsize: int = 192
    nlayers: int = 12
    nhead: int = 6
    features_per_group: int = 2
    max_num_classes: int | None = None
    num_buckets: int = 1000
    embedding_seed: int = 0
    inference_precision: str = "auto"
    inference_config: dict | None = None
    member_batch_size: int = 1

    @classmethod
    def release_recipe(cls, task):
        import json
        from importlib.resources import files

        kind = "classifier" if task == "classification" else "regressor"
        package = cls.__module__.rsplit(".", 1)[0]
        return json.loads(files(package).joinpath(f"{kind}_recipe.json").read_text(encoding="utf-8"))

    def table_recipe(self):
        return self.inference_config or self.release_recipe(self.task)

    def __post_init__(self):
        super().__post_init__()
        if self.member_batch_size < 1:
            raise ValueError("member_batch_size must be positive")
        if self.max_num_classes is None:
            object.__setattr__(
                self, "max_num_classes", 0 if self.task == "regression" else 10
            )
        if self.task == "regression" and (
            self.max_num_classes != 0 or self.num_buckets < 2
        ):
            raise ValueError(
                "Regression needs max_num_classes=0 and at least two buckets"
            )
        if self.task == "classification" and self.max_num_classes < 2:
            raise ValueError("TabPFN v2 requires a classification configuration")
