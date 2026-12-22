# Adapted from MIT-licensed TabSwift and TabArena; see NOTICE.
"""Table encoding and ensemble recipe used by the TabArena TabSwift adapter."""

import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer

from ...context import CacheBlock
from .._member_icl import ShiftedMemberContext
from ...preprocessing.columns import column_series, encode_category_codes, encoded_feature_matrix
from ...tab_tensor import TabTensor
from ...preprocessing.ensemble import IndexShuffler
from ...preprocessing.sklearn import normal_ranks_tensor
from ...preprocessing.transforms import resolve_array_transforms
from ...task import (
    TabSchema,
    context_labels,
    regression_targets,
)
from ._preprocessing import PreprocessingPipeline, UniqueFeatureFilter


class TabSwiftSupport(ShiftedMemberContext):
    def __init__(
        self,
        head,
        x,
        y,
        categorical_columns,
        *,
        norm_methods=None,
        feat_shuffle_method="latin",
        class_shift=True,
        outlier_threshold=None,
        softmax_temperature=None,
        average_logits=None,
        use_hierarchical=True,
        enable_dim_reduction=True,
        pca_dim=None,
    ):
        self.head = head
        config = head.config
        self.schema, frame = TabSchema.fit(x, categorical_columns, preserve_tensor=True)
        self.vocabularies = {
            col: column_series(frame, col).astype("category").cat.categories
            for col in self.schema.categorical
        }
        self.imputer = SimpleImputer(strategy="mean", keep_empty_features=True)
        self.quantiles = None
        self.pca_state = {}
        self.enable_dim_reduction = enable_dim_reduction
        self.pca_dim = head.network.max_dim if pca_dim is None else pca_dim
        if not 0 < self.pca_dim <= head.network.max_dim:
            raise ValueError("pca_dim must fit the TabSwift checkpoint input")
        self.unique = UniqueFeatureFilter()
        features = self.unique.fit_transform(self._encode(frame, fit=True))
        if not features.shape[1]:
            raise ValueError("TabSwift needs at least one non-constant feature")
        targets = self._fit_targets(y, len(frame), use_hierarchical)

        pre = config.preprocessing
        if norm_methods is None:
            norm_methods = config.default_transforms if pre is None else pre.transforms
        norm_methods, threshold, pre = resolve_array_transforms(
            norm_methods, pre, outlier_threshold
        )
        if not norm_methods:
            raise ValueError("TabSwift needs at least one normalization method")
        # TabSwift draws feature orders even for a single member.
        orders = IndexShuffler(
            features.shape[1], feat_shuffle_method, random_state=config.seed
        ).shuffle(max(2, config.num_estimators))
        if feat_shuffle_method == "random":
            orders = orders[:config.num_estimators]
        self.fit_shifted_members(
            features, targets, orders, norm_methods,
            class_shift=class_shift, preprocessing=pre, batch_size=config.estimator_batch_size,
            temperature=softmax_temperature, average_logits=average_logits,
            release_pipeline=lambda method: PreprocessingPipeline(method, threshold),
        )

    def _cached_stage(self, values, *, labels=None, kv=None):
        weight = self.head.network.x_linear.weight
        x = torch.as_tensor(values, device=weight.device, dtype=weight.dtype)
        if labels is not None:
            targets = torch.as_tensor(labels, device=x.device)
            return self.head._cached_rows(x, labels=targets, mode=self.cache_mode)
        count = None if self.classes is None else len(self.classes)
        logits = self.head.decode_query(x, (self.cache_mode, count, kv))
        return logits if count is None or self.average_logits else (logits / self.temperature).softmax(-1)

    def build_cache(self, stream_from_cpu, mode):
        self.cache_mode = mode
        if self.classes is not None and len(self.classes) > self.head.network.icl_predictor.max_classes:
            return "support"
        self.fit_groups(
            self._batches(None),
            lambda batch: self._cached_stage(batch[0], labels=batch[1]),
            stream_from_cpu=stream_from_cpu,
        )
        self.targets = None
        for processor in self.processors.values():
            processor.X_transformed_ = None
        return mode

    def cache_blocks(self):
        if self.cache is not None:
            offset = 0
            for layers in self.cache.resident_batches():
                first = layers[0][0]
                members = tuple(range(offset, offset + first.shape[0]))
                for index, kv in enumerate(layers):
                    yield CacheBlock(self.cache_mode, kv, members, index)
                offset += len(members)
        if self.pca_state:
            yield CacheBlock("pca", self.pca_state)

    def move_cache(self, device):
        # AutoGluon moves fitted fold models when it saves and restores them.
        super().move_cache(device)
        self.pca_state = {
            name: value.to(device) for name, value in self.pca_state.items()
        }

    def _fit_targets(self, y, rows, hierarchical):
        self.classes = None
        if self.head.task == "classification":
            self.classes, targets = np.unique(
                context_labels(y, rows), return_inverse=True
            )
            if (
                not hierarchical
                and len(self.classes) > self.head.network.icl_predictor.max_classes
            ):
                raise ValueError(
                    "Enable hierarchical classification for this number of classes"
                )
            return targets
        targets = regression_targets(y, rows).astype(np.float32)
        self.target_mean = float(targets.mean())
        self.target_std = float(targets.std()) or 1.0
        return (targets - self.target_mean) / self.target_std

    def _encode_category(self, frame, name):
        vocab = self.vocabularies[name]
        return frame.category_codes(name, vocab).cpu().numpy()

    def _encode(self, frame, *, fit=False):
        if isinstance(frame, TabTensor):
            # Mixed pandas blocks are column-major. Preserve the imputer's reduction order.
            array = encoded_feature_matrix(
                frame, self.vocabularies, self._encode_category,
                order="F" if self.vocabularies else "C",
            )
        else:
            array = encode_category_codes(frame, self.vocabularies).to_numpy(dtype=np.float32, na_value=np.nan)
        array = (
            self.imputer.fit_transform(array) if fit else self.imputer.transform(array)
        )
        if not self.enable_dim_reduction or array.shape[1] <= self.pca_dim:
            return array

        device = self.head.network.x_linear.weight.device
        if fit:
            self.quantiles = QuantileTransformer(
                n_quantiles=min(len(array), 1000),
                output_distribution="normal",
                random_state=self.head.config.seed,
            )
        array = (
            self.quantiles.fit_transform(array)
            if fit
            else self.quantiles.transform(array)
        )
        tensor = torch.as_tensor(array, dtype=torch.float32, device=device)
        with torch.autocast(device.type, enabled=False):
            return self._project(tensor, fit=fit).detach().cpu().numpy()

    def _project(self, tensor, *, fit):
        mean = tensor.mean(0) if fit else self.pca_state["mean"].to(tensor.device)
        centered = tensor - mean
        if fit:
            u, s, v = torch.svd_lowrank(centered, q=self.pca_dim)
            indices = u.abs().argmax(0)
            signs = u[indices, torch.arange(u.shape[1], device=tensor.device)].sign()
            reduced = u * s.unsqueeze(0) * signs
            self.pca_state = {
                "mean": mean,
                "projection": v * signs,
                "reduced_mean": reduced.mean(0),
                "reduced_variance": reduced.var(0, unbiased=False),
            }
        else:
            reduced = centered @ self.pca_state["projection"].to(tensor.device)
        return (
            (reduced - self.pca_state["reduced_mean"].to(tensor.device))
            / (self.pca_state["reduced_variance"].to(tensor.device) + 1e-6).sqrt()
        )

    query_only = True

    def query_features(self, x):
        frame = self.schema.align(x, preserve_tensor=True)
        return self.unique.transform(self._encode(frame))

    def tensor_features(self, frame):
        frame = encode_category_codes(frame, self.vocabularies)
        x = frame.numeric_values(frame.columns).cpu()
        x = torch.where(x.isnan(), x.new_tensor(self.imputer.statistics_), x)
        if self.pca_state:
            device = self.head.network.x_linear.weight.device
            with torch.autocast(device.type, enabled=False):
                ranks = normal_ranks_tensor(x, self.quantiles)
                x = self._project(ranks.to(device), fit=False).cpu()
        return x[:, self.unique.features_to_keep_]

    def forward_group(self, values, labels, orders, state):
        if state is not None:
            return self._cached_stage(values, kv=state)
        weight = self.head.network.x_linear.weight
        return self.head(
            torch.as_tensor(values, device=weight.device, dtype=weight.dtype),
            torch.as_tensor(labels, device=weight.device, dtype=weight.dtype),
            return_logits=self.average_logits, temperature=self.temperature,
        )
