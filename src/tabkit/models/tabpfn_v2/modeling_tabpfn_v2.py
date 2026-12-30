"""TabPFN v2's two-axis backbone and task-specific inference recipes."""

from dataclasses import asdict, replace
from pathlib import Path

import torch

from ...context import PreparedContext
from ...modeling_outputs import FeatureSite
from .._tabpfn_shared.bar_distribution import FullSupportBarDistribution
from .._tabpfn_shared.modeling import TabPFNBackbone, TabPFNTaskMixin
from . import network
from .configuration_tabpfn_v2 import TabPFNV2Config


class TabPFNV2Backbone(TabPFNBackbone):
    component_paths = {
        "feature_encoder": "network.feature_group_embedder",
        "head": "network.output_projection",
    }
    config_class = TabPFNV2Config
    architecture_module = network

    @property
    def release_member_class(self):
        from .processing_tabpfn_v2 import TabPFNV2Member

        return TabPFNV2Member

    @property
    def release_ensemble_types(self):
        from .processing_tabpfn_v2 import CachedClassifier, CachedRegressor

        return CachedClassifier, CachedRegressor

    @classmethod
    def release_recipe(cls, task):
        return cls.config_class.release_recipe(task)

    def __init__(self, config):
        if config.inference_config is None:
            config = replace(config, inference_config=self.release_recipe(config.task))
        super().__init__(config)
        fields = asdict(config)
        fields["seed"] = config.embedding_seed
        self.task_type = (
            "multiclass" if config.task == "classification" else "regression"
        )
        self.architecture, _ = self.architecture_module.parse_config(fields)
        self.network = self.architecture_module.get_architecture(self.architecture)
        if config.attention_backend != "native":
            from .attention import TabPFNRowAttention

            for block in self.network.blocks:
                block.per_column_attention_between_cells = TabPFNRowAttention(
                    block.per_column_attention_between_cells, config
                )
        if config.task == "regression":
            # New models start with uniform borders in standardized target space.
            # Imported models overwrite these buffers with the trained criterion.
            self.criterion = FullSupportBarDistribution(
                torch.linspace(-3, 3, config.num_buckets + 1)
            )

    def forward(self, x, y_context):
        """Extract query embeddings from [rows, batch, features] and context labels."""
        return self.network.query_embeddings(x, y_context.to(x))

    @classmethod
    def from_native_checkpoint(
        cls,
        path,
        *,
        num_estimators=1,
        member_batch_size=1,
        preprocessing=None,
        postprocessing=None,
        seed=0,
        attention_backend="native",
        attention_chunk_size=256,
        inference_precision="auto",
    ):
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
        family = checkpoint.get("architecture_name", "tabpfn_v2")
        if family == "base":
            family = "tabpfn_v2_5"
        if family != cls.config_class.model_type:
            raise ValueError(
                f"Expected {cls.config_class.model_type} checkpoint, got {family}"
            )
        architecture, _ = cls.architecture_module.parse_config(checkpoint["config"])
        task = "classification" if architecture.max_num_classes >= 2 else "regression"
        if getattr(cls, "task", task) != task:
            raise ValueError(f"Expected {family} {cls.task} checkpoint")
        fields = asdict(architecture)
        fields.pop("name")
        if "seed" in fields:
            fields["embedding_seed"] = fields.pop("seed")
        recipe = cls.release_recipe(task)
        saved_recipe = dict(checkpoint.get("inference_config") or {})
        if "CONSTANT_FEATURE_COUNT" in saved_recipe:
            saved_recipe["FEATURE_SUBSAMPLING_CONSTANT_FEATURE_COUNT"] = (
                saved_recipe.pop("CONSTANT_FEATURE_COUNT")
            )
        for view in saved_recipe.get("PREPROCESS_TRANSFORMS", []):
            view.setdefault("max_onehot_cardinality", None)
            view.setdefault("random_sign_flip_numericals", False)
        recipe.update(saved_recipe)
        config = cls.config_class(
            **fields,
            task=task,
            attention_backend=attention_backend,
            attention_chunk_size=attention_chunk_size,
            inference_config=recipe,
            inference_precision=str(inference_precision).removeprefix("torch."),
            num_estimators=num_estimators,
            member_batch_size=member_batch_size,
            preprocessing=preprocessing,
            postprocessing=postprocessing,
            seed=seed,
        )
        state = checkpoint["state_dict"]
        model = cls._from_network_state(
            config, {k: v for k, v in state.items() if not k.startswith("criterion.")}
        )
        criterion = {
            k.removeprefix("criterion."): v
            for k, v in state.items()
            if k.startswith("criterion.")
        }
        if task == "regression":
            model.criterion.load_state_dict(criterion, strict=True, assign=True)
        elif criterion:
            raise ValueError(
                "Unexpected criterion weights in a classification checkpoint"
            )
        return model


class _TabPFNV2Head(TabPFNTaskMixin, TabPFNV2Backbone):
    row_embedding_site = ("network.output_projection", 0)
    row_embeddings_batch_first = False
    icl_layer_path = "network.blocks"
    feature_embedding_site = FeatureSite(
        "network.blocks.0", grouped=True, suffix_tokens=1, joint_rows=True
    )

    def _regression_loss(self, scores, target):
        return self.criterion(scores, target)

    def _icl_rows(self, state):
        # The last token of each row represents its target, as in the decoder.
        return state[:, :, -1]

    def forward(self, x, y_context):
        """Return differentiable native [query rows, batch, class] scores."""
        return self.network(x, y_context.to(x))

    default_table_recipe = "official"

    @property
    def context_class_limit(self):
        return self.config.max_num_classes

    @property
    def context_borders(self):
        return self.criterion.borders

    def prepare_context(
        self,
        x_context,
        y_context,
        *,
        categorical_columns=None,
        stream_from_cpu=False,
        recipe=None,
    ):
        recipe = self._table_recipe(recipe)
        if recipe == "common":
            return super().prepare_context(
                x_context,
                y_context,
                categorical_columns=categorical_columns,
                stream_from_cpu=stream_from_cpu,
                recipe="common",
            )
        if recipe != "official":
            raise ValueError(f"Unknown table recipe {recipe!r}")
        from .processing_tabpfn_v2 import V2CachedContext

        state = V2CachedContext.fit(
            self,
            x_context,
            y_context,
            categorical_columns,
            cache_content="kv",
            stream_from_cpu=stream_from_cpu,
        )
        kind = "support" if state.estimator.constant is not None else "kv"
        return PreparedContext(state, kind=kind, rows=len(x_context), owner=self)

    def _episode_support(self, task):
        return self.prepare_support(
            task.x_context,
            task.y_context,
            categorical_columns=task.categorical_columns,
            exclusive_network=True,
        )


class TabPFNV2ForTabClassification(_TabPFNV2Head):
    task = "classification"


class TabPFNV2ForTabRegression(_TabPFNV2Head):
    supports_distribution = True
    task = "regression"
