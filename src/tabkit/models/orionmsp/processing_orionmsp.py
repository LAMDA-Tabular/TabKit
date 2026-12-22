"""The released Orion-MSP classifier's fitted table and ensemble recipe."""

import numpy as np
import torch

from ...context import CacheBlock
from ...preprocessing.ensemble import IndexShuffler
from ...preprocessing.sklearn import (
    OrdinalFrameEncoder,
    PreprocessingPipeline,
    UniqueFeatureFilter,
)
from ...preprocessing.transforms import resolve_array_transforms
from ...stage_batching import EncoderStages
from ...task import TabSchema, context_labels
from .._member_icl import ShiftedMemberContext
from .configuration_orionmsp import DEFAULT_TRANSFORMS


class OrionMSPSupport(ShiftedMemberContext):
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
        inference_config=None,
        memory_budget_mb=None,
        offload_mode=None,
        disk_offload_dir=None,
        verbose=False,
    ):
        self.head = head
        self.cache = None
        self.schema, frame = TabSchema.fit_array(x, categorical_columns, preserve_mixed=True)
        if self.schema.named or self.schema.categorical:
            self.encoder, features = OrdinalFrameEncoder.fit_transform(frame, self.schema)
        else:
            self.encoder, features = None, np.asarray(frame)
        # UniqueFeatureFilter expects finite inputs; retain the reference's NaN
        # treatment for positional arrays, which bypass ordinal imputation.
        self.feature_mask = self._feature_mask(features)
        features = features[:, self.feature_mask].astype(np.float32)
        seen = np.isfinite(features)
        sums = np.where(seen, features, 0).sum(0)
        self.fill_values = sums / seen.sum(0).clip(min=1)
        fitted = self._fill(features)
        varying = np.any(fitted[1:] != fitted[0], axis=0).sum()
        self.scale = np.sqrt(fitted.shape[1] / max(int(varying), 1))
        self.classes, self.targets = np.unique(
            context_labels(y, len(frame)), return_inverse=True
        )
        if len(self.classes) > head.max_classes and not use_hierarchical:
            raise ValueError("Enable hierarchical classification for this class count")

        config = head.config
        self.shape = features.shape
        self.stage_options = dict(
            inference_config=inference_config, memory_budget_mb=memory_budget_mb, verbose=verbose,
            offload_mode=offload_mode, disk_offload_dir=disk_offload_dir,
        )
        pre = config.preprocessing
        if norm_methods is None:
            methods = DEFAULT_TRANSFORMS if pre is None else pre.transforms
        elif isinstance(norm_methods, str):
            methods = (norm_methods,)
        else:
            methods = norm_methods or ("none", "power")
        methods, threshold, pre = resolve_array_transforms(
            methods, pre, outlier_threshold
        )
        orders = IndexShuffler(
            fitted.shape[1], feat_shuffle_method, random_state=config.seed
        ).shuffle(config.num_estimators)
        self.fit_shifted_members(
            fitted * self.scale, self.targets, orders, methods,
            class_shift=class_shift, preprocessing=pre,
            batch_size=1 if frame.shape[1] > 500 else config.estimator_batch_size,
            temperature=softmax_temperature, average_logits=average_logits,
            release_pipeline=lambda method: PreprocessingPipeline(method, threshold, config.seed),
        )

    def _encode(self, x):
        if self.encoder is not None:
            return self.encoder.transform_array(x)
        frame = self.schema.align_array(x, preserve_mixed=True)
        return np.asarray(frame)

    @staticmethod
    def _feature_mask(features):
        if np.isfinite(features).all():
            return UniqueFeatureFilter().fit(features).features_to_keep_
        mask = np.array(
            [np.unique(column).size > 1 for column in features.T], dtype=bool
        )
        if not mask.any():
            mask[0] = True
        return mask

    def _fill(self, features):
        # TabTune's validation copies into C order before scaling. Match its
        # reduction order so tiny differences do not cross FP16 boundaries.
        values = features.copy(order="C")
        np.copyto(
            values, self.fill_values, where=~np.isfinite(values), casting="unsafe"
        )
        return values

    def _settings(self, device):
        if getattr(self, "_stage_device", None) != device:
            self._stages = EncoderStages.for_table(
                device, self.shape, use_amp=self.head.config.use_amp and device.type == "cuda",
                use_fa3=False, **self.stage_options,
            )
            self._stage_device = device
        return self._stages

    def _rows(self, values, targets, orders, *, query_only=False):
        weight = next(self.head.parameters())
        cfg = self._settings(weight.device)
        values = torch.as_tensor(values, device=weight.device, dtype=weight.dtype)
        with torch.autocast(weight.device.type, enabled=False):
            cells = self.head.col_embedder(values, train_size=targets.shape[1],
                                          feature_shuffles=list(orders), mgr_config=cfg.COL_CONFIG)
            if query_only:
                cells = cells[:, targets.shape[1]:]
            return self.head.row_interactor(cells, mgr_config=cfg.ROW_CONFIG).to(weight.device)

    def _encode_member_group(self, batch):
        values, targets, orders, _ = batch
        rows = self._rows(values, targets, orders)
        net = self.head.icl_predictor
        cfg = self._settings(rows.device)
        with torch.autocast(rows.device.type, enabled=rows.is_cuda and cfg.ICL_CONFIG.use_amp):
            latents = None
            if net.memory.has_memory():
                latents = net.memory.write(rows)
                rows = net.memory.read(rows, latents)
            labels = torch.as_tensor(targets, device=rows.device, dtype=torch.float32)
            rows = rows + net.y_encoder(labels)
            if net.thinking_tokens is not None:
                rows = torch.cat((rows, net.thinking_tokens.expand(len(rows), -1, -1)), 1)
            layers = []
            for block in net.tf_icl.blocks:
                layers.append(rows)
                if len(layers) < len(net.tf_icl.blocks):
                    rows = block(rows, attn_mask=rows.shape[1])
        return {"memory": latents, "layers": layers}

    def build_cache(self, stream_from_cpu):
        if len(self.classes) > self.head.max_classes:
            return "support"
        self.fit_groups(
            self._batches(None),
            self._encode_member_group,
            stream_from_cpu=stream_from_cpu,
        )
        return "repr"

    def cache_blocks(self):
        if self.cache is not None:
            start = 0
            for tree in self.cache.resident_batches():
                stop = start + len(tree["layers"][0])
                yield CacheBlock("support_repr", tree, tuple(range(start, stop)))
                start = stop

    def _decode(self, values, targets, orders, tree):
        rows = self._rows(values, targets, orders, query_only=True)
        net = self.head.icl_predictor
        cfg = self._settings(rows.device)
        with torch.autocast(rows.device.type, enabled=rows.is_cuda and cfg.ICL_CONFIG.use_amp):
            if tree["memory"] is not None:
                rows = net.memory.read(rows, tree["memory"])
            for block, support in zip(net.tf_icl.blocks, tree["layers"], strict=True):
                rows = block(rows, support, support)
            scores = net.decoder(net.ln(rows))[..., :len(self.classes)]
            return scores if self.average_logits else (scores / self.temperature).softmax(-1)

    normalize_output = True

    def query_features(self, x):
        features = self._encode(x)[:, self.feature_mask].astype(np.float32)
        return self._fill(features) * self.scale

    def tensor_features(self, frame):
        values = (
            self.encoder.query_tensor(frame) if self.encoder is not None
            else frame.numeric_values(frame.columns).cpu()
        )
        x = values[:, self.feature_mask].float()
        # The release fills in float32 and multiplies by a NumPy float64 factor.
        # Rounding before rank interpolation can split a repeated category knot.
        filled = torch.where(torch.isfinite(x), x, x.new_tensor(self.fill_values))
        return filled.double() * float(self.scale)

    def forward_group(self, values, targets, orders, state):
        if state is not None:
            return self._decode(values, targets, orders, state).float()
        weight = next(self.head.parameters())
        return self.head(
            torch.as_tensor(values, device=weight.device, dtype=weight.dtype),
            torch.as_tensor(targets, device=weight.device, dtype=weight.dtype),
            feature_shuffles=list(orders),
            return_logits=self.average_logits,
            softmax_temperature=self.temperature,
            inference_config=self._settings(weight.device),
        ).float()
