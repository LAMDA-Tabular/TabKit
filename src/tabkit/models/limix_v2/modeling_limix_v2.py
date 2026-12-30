"""LimiX-2-1016 native backbone and prediction heads. Built with StableAI LimiX."""

import torch
from torch import nn

from ...configuration import resolve_view_recipe
from ...modeling_outputs import FeatureSite
from ...modeling_utils import CachedSupportMixin, TabModel
from ...nn._backends import configure_operators
from .configuration_limix_v2 import LimiXV2Config
from .inference import prediction_weights
from .layers import FeatureEmbedding, LimiXV2Layer, norm


class LimiXV2Backbone(TabModel):
    """Encode a joint table and return its flattened query target tokens."""

    component_paths = {
        "feature_encoder": "feature_embedding",
        "head": "decoder",
    }
    config_class = LimiXV2Config
    supports_input_grad = True
    feature_embedding_site = FeatureSite("feature_embedding", grouped=True)
    icl_layer_path = "layers"

    def _icl_rows(self, state):
        return state[:, :, -self.config.target_tokens:].flatten(-2)

    def __init__(self, config):
        super().__init__(config)
        width = config.width
        target_width = width * config.target_tokens
        self.feature_embedding = FeatureEmbedding(width)
        self.position = nn.Linear(width // 4, width)
        self.task_embedding = nn.Embedding(3, width)
        self.query_embedding = nn.Embedding(1, target_width)
        if config.task == "classification":
            self.label_embedding = nn.Embedding(config.max_classes, target_width)
        else:
            self.label_embedding = nn.Sequential(
                nn.Linear(1, target_width // 2),
                nn.GELU(),
                nn.Linear(target_width // 2, target_width),
                norm(target_width),
            )
        self.layers = nn.ModuleList(LimiXV2Layer(config) for _ in range(config.layers))
        self.output_norm = norm(width, False)
        configure_operators(self, config)

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        spec = raw["config"]
        if raw.get("arch_version") != "2.0" or (
            spec["embed_dim"],
            spec["nlayers"],
            spec["nhead"],
            spec["num_cls_tokens"],
            spec["features_per_group"],
            spec["layer_arch"],
            spec["cls_only_start_layer"],
            spec["dsti_feature_interaction_mode"],
        ) != (256, 24, 8, 4, 2, "smf", -1, "sample_split"):
            raise ValueError("Expected the released LimiX-2-1016 architecture")
        config = cls.config_class(
            **{"task": getattr(cls, "task", "classification"), **options}
        )
        weights = prediction_weights(raw["state_dict"], config.task)
        if cls is LimiXV2Backbone:
            weights = {
                k: v
                for k, v in weights.items()
                if not k.startswith(("adapter.", "adapter_norm.", "decoder."))
                and k != "borders"
            }
        return cls._from_network_state(config, weights, assign=True, whole_model=True)

    def _positions(self, features, seed):
        generator = torch.Generator(device=features.device).manual_seed(
            self.config.seed if seed is None else seed
        )
        positions = torch.randn(
            features.size(2),
            self.position.in_features,
            device=features.device,
            dtype=features.dtype,
            generator=generator,
        )
        return self.position(positions)

    def _label_tokens(self, x, y):
        classification = self.config.task == "classification"
        if classification:
            # The release maps each episode's observed labels to sorted contiguous IDs.
            labels = torch.stack(
                [row.unique(sorted=True, return_inverse=True)[1] for row in y]
            )
            if labels.max() >= self.config.max_classes:
                raise ValueError(
                    f"LimiX-2 native head supports up to {self.config.max_classes} classes"
                )
            targets = self.label_embedding(labels)
        else:
            targets = self.label_embedding(y.to(x).unsqueeze(-1))
        return targets

    def forward(self, x, y_context, *, seed=None, store=None, kv=None):
        """Use the labeled prefix for a joint forward or only new rows with a cache."""
        if x.ndim != 3 or not x.size(0) or not x.size(2):
            raise ValueError("Expected [batch, rows, features]")
        x = x.to(self.position.weight)
        if kv is None:
            if y_context.ndim != 2 or x.size(0) != y_context.size(0):
                raise ValueError("Expected [batch, support rows]")
            support = y_context.size(1)
            if not 0 < support <= x.size(1) or (support == x.size(1) and store is None):
                raise ValueError("Provide at least one support row and one query row")
        else:
            support = 0
        features = self.feature_embedding(x, support, store=store, cache=kv)
        positions = self._positions(features, seed) if kv is None else kv["positions"]
        features = features + positions
        if store is not None:
            store["positions"] = positions
            store["layers"] = []
        classification = self.config.task == "classification"
        targets = self.query_embedding.weight.expand(x.size(0), x.size(1) - support, -1)
        if support:
            targets = torch.cat((self._label_tokens(x, y_context.to(x.device)), targets), dim=1)
        targets = targets.unflatten(-1, (self.config.target_tokens, -1))
        targets = targets + self.task_embedding.weight[int(not classification)]
        cells = torch.cat((features, targets), dim=2)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            cells = cells.to(torch.get_autocast_dtype("cuda"))
        layers = None if store is None else store["layers"]
        for i, layer in enumerate(self.layers):
            cells = layer(cells, support, kv=None if kv is None else kv["layers"][i], store=layers)
        return self.output_norm(
            cells[:, support:, -self.config.target_tokens :]
        ).flatten(-2)


class _LimiXV2Head(CachedSupportMixin, LimiXV2Backbone):
    supports_member_scores = True
    tensor_query_requires = {"preprocessing": {"backend": "torch"}}
    row_embedding_site = ("decoder", 0)
    context_kind = "kv"

    def encode_support(self, support, labels, *, seed=None):
        state = {}
        super().forward(support, labels, seed=seed, store=state)
        return state

    def decode_query(self, query, state):
        return self(query, None, kv=state)

    def __init__(self, config):
        super().__init__(config)
        size = config.target_tokens * config.width
        cls = config.task == "classification"
        bottleneck = size // (4 if cls else 2)
        self.adapter = nn.Sequential(
            nn.Linear(size, bottleneck), nn.GELU(), nn.Linear(bottleneck, size)
        )
        self.adapter_norm = norm(size)
        self.adapter_norm.rmsnorm_backend = config.rmsnorm_backend
        layers = [nn.Linear(size, 4 * size), nn.GELU()]
        if cls:
            layers.extend([nn.Linear(4 * size, 4 * size), nn.GELU()])
        layers.append(nn.Linear(4 * size, config.max_classes if cls else config.bins))
        self.decoder = nn.Sequential(*layers)

    def forward(self, x, y_context, *, seed=None, store=None, kv=None):
        hidden = super().forward(x, y_context, seed=seed, store=store, kv=kv)
        return self.decoder(self.adapter_norm(self.adapter(hidden)))

    def prepare_support(
        self, x, y, *, categorical_columns=None, recipe=None, **options
    ):
        recipe = resolve_view_recipe(recipe, self.config.member_transforms)
        if recipe == "official":
            from .official import prepare_official

            return prepare_official(self, x, y, categorical_columns, **options)
        if recipe != "common" or options:
            raise ValueError(
                f"Unknown LimiX-2 recipe or options: {recipe}, {list(options)}"
            )
        from .processing_limix_v2 import prepare_support

        return prepare_support(self, x, y, categorical_columns)


class LimiXV2ForTabClassification(_LimiXV2Head):
    task = "classification"
    classification_output = "logits"


class LimiXV2ForTabRegression(_LimiXV2Head):
    task = "regression"
    regression_output = "bucket_logits"

    def output_borders(self, device):
        return self.borders

    def __init__(self, config):
        super().__init__(config)
        self.register_buffer("borders", torch.linspace(-3, 3, config.bins + 1))
