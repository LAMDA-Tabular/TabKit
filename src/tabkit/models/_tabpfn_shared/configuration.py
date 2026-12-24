"""Keep checkpoint calibration independent of the selected input views."""

from dataclasses import dataclass

from ...configuration import CacheTraversalMixin, NativeViewConfig


@dataclass(frozen=True, kw_only=True)
class TabPFNProcessingConfig(CacheTraversalMixin, NativeViewConfig):
    """Resolve feature and output settings from the same release independently."""

    member_fields = {
        **NativeViewConfig.member_fields,
        "feature_shuffle": "config.inference_config.FEATURE_SHIFT_METHOD",
        "class_shuffle": "config.inference_config.CLASS_SHIFT_METHOD",
        "target_transforms": "config.inference_config.REGRESSION_Y_PREPROCESS_TRANSFORMS",
    }
    transform_names = ("none", "identity", "power", "robust", "rank_gaussian")
    member_choices = {
        "feature_shuffle": {"random": "shuffle", "none": None},
        "class_shuffle": {"random": "shuffle", "shift": "rotate", "none": None},
    }

    def table_recipe(self):
        return self.inference_config

    def _member_defaults(self, key):
        # Recipe previews use release defaults until a checkpoint is loaded.
        if key == "inference_config":
            return self.table_recipe()
        return super()._member_defaults(key)

    def permutations(self):
        recipe = self.table_recipe()
        names = {None: "none", "rotate": "shift", "shuffle": "random"}
        return tuple(
            names[recipe.get(key, "shuffle")]
            for key in ("FEATURE_SHIFT_METHOD", "CLASS_SHIFT_METHOD")
        )

    def processing_defaults(self, context):
        if self.preprocessing is not None or context.get("recipe") == "common":
            columns, classes = self.permutations()
            return {
                "input_recipe": "common",
                "features": {"feature_shuffle": columns},
                "member_target": classes if self.task == "classification" else "standardize",
            }
        recipe = self.table_recipe()
        views = recipe.get("PREPROCESS_TRANSFORMS", ())
        return {
            "input_recipe": "official",
            "transform_option": "member_transforms",
            "features": {
                "transforms": self.member_transforms or tuple(v["name"] for v in views),
                "views": views or "checkpoint",
                "feature_shuffle": recipe.get("FEATURE_SHIFT_METHOD"),
            },
            "member_target": recipe.get(
                "CLASS_SHIFT_METHOD"
                if self.task == "classification"
                else "REGRESSION_Y_PREPROCESS_TRANSFORMS"
            ),
            "checkpoint": recipe,
        }

    @staticmethod
    def calibration(recipe):
        return {
            "temperature": recipe.get("SOFTMAX_TEMPERATURE", 1.0),
            "average_logits": recipe.get("AVERAGE_BEFORE_SOFTMAX", False),
        }

    def output_defaults(self):
        return self.calibration(self.table_recipe())
