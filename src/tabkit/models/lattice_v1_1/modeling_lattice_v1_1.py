"""Lattice 1.1 uses the interleaved encoder with typed cells and gated depth mixing."""

import torch

from ...context import PreparedContext
from ...modeling_utils import OptionalCacheMixin
from ...nn._backends import with_fused_kernels
from ..kumo.modeling_kumo import KumoHeadMixin, KumoBackbone, KumoNetwork
from .configuration_lattice_v1_1 import NATIVE_CLASSES, LatticeV11Config
from .layers import LatticeICL, LatticeRows


def group_bounds(classes, limit):
    """Use the same balanced partition for row labels and hierarchical predictions."""
    groups = min(limit, (classes + limit - 1) // limit)
    size, extra = divmod(classes, groups)
    return [i * size + min(i, extra) for i in range(groups + 1)]


def dense_class_probabilities(rows, labels, *, num_classes, max_classes, predict):
    """Batch the root call for members with dense IDs covering the same vocabulary.

    Each member can have different class counts. Below the root, evaluate
    one member at a time so no padding enters a child's support.
    """
    if max_classes < 2:
        raise ValueError("Hierarchical classification needs at least two classes per node")
    if num_classes <= max_classes:
        return predict(rows, labels, num_classes).float()

    bounds = group_bounds(num_classes, max_classes)
    groups = len(bounds) - 1
    group_ids = torch.bucketize(labels.contiguous(), labels.new_tensor(bounds[1:-1]), right=True)
    weights = predict(rows, group_ids, groups).float()
    n = labels.size(1)
    children = []
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        members = []
        for table, target, mask in zip(rows, labels, group_ids == i, strict=True):
            joint = torch.cat((table[:n][mask], table[n:]))
            child = dense_class_probabilities(
                joint.unsqueeze(0), (target[mask] - lo).unsqueeze(0),
                num_classes=hi - lo, max_classes=max_classes, predict=predict,
            )
            members.append(child)
        children.append(weights[..., i : i + 1] * torch.cat(members))
    return torch.cat(children, dim=-1)


class LatticeV11Network(KumoNetwork):
    row_encoder_class = LatticeRows
    icl_predictor_class = LatticeICL
    fused_backend = "torch"

    @with_fused_kernels
    def query_embeddings(self, *args, **kwargs):
        return super().query_embeddings(*args, **kwargs)

    @with_fused_kernels
    def many_class_logits(self, x, y, mask, classes, *, row_labels=None):
        rows = self.row_embedding(
            x, y if row_labels is None else row_labels, mask,
            num_classes=classes if row_labels is None else NATIVE_CLASSES,
        )

        def predict(x, y, width):
            logits = self.head(self.icl_block(x, y))
            return (logits[..., :width].float() / 0.9).softmax(-1)

        probs = dense_class_probabilities(
            self.row_project(rows), y, num_classes=classes, max_classes=NATIVE_CLASSES, predict=predict
        )
        return (probs + 1e-6).log()


def _network_key(key):
    if key.startswith("icl_block.head."):
        return key.removeprefix("icl_block.")
    key = key.replace(".attn.query_scaling.", ".attn.sdpa.query_scaling.")
    for projection in ("up", "gate", "down"):
        key = key.replace(f".mlp.1.{projection}_lin.", f".mlp.1.w_{projection}.")
    return key


class LatticeV11Backbone(KumoBackbone):
    config_class = LatticeV11Config
    network_class = LatticeV11Network

    @classmethod
    def from_native_checkpoint(cls, path, *, size=None, **options):
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        meta = raw.get("config", {})
        if raw.get("model_impl") != "lattice_v1_1" or meta.get("lattice_version") != "1.1":
            raise ValueError("Expected a Lattice 1.1 checkpoint")
        task = getattr(cls, "task", meta["task"])
        if task != meta["task"] or size is not None and size != meta["model_size"]:
            raise ValueError("Lattice 1.1 checkpoint does not match the requested size or task")
        config = cls.config_class(size=meta["model_size"], task=task, **options)
        weights = {_network_key(k): v for k, v in raw["state_dict"].items()}
        return cls._from_network_state(config, weights, assign=True)


class _LatticeV11Head(OptionalCacheMixin, KumoHeadMixin, LatticeV11Backbone):
    # Only expose capabilities provided by the 1.1 context and row encoder.
    supports_member_scores = False
    can_capture_support = False
    tensor_query_requires = None
    feature_embedding_site = None

    @staticmethod
    def _cache_content(requested):
        if requested not in ("auto", "kv"):
            raise ValueError("Lattice 1.1 stores projected KV")
        return "kv"

    @torch.no_grad()
    def prepare_context(
        self, x, y, *, categorical_columns=None, cache=True, stream_from_cpu=False,
        cache_content="auto",
    ):
        from .processing_lattice_v1_1 import LatticeV11Context, shared_context

        self._cache_content(cache_content)
        factory = LatticeV11Context if self.config.preprocessing is None else shared_context
        state = factory(self, x, y, categorical_columns, cache, stream_from_cpu)
        kind = "kv" if state.cache is not None else "support"
        return PreparedContext(state, kind=kind, rows=len(x), owner=self)


class LatticeV11ForTabClassification(_LatticeV11Head):
    task = "classification"


class LatticeV11ForTabRegression(_LatticeV11Head):
    task = "regression"
