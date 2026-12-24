"""SDK-independent common table recipe, task decoding and member-group KV."""

import torch

from ...context import CacheBlock
from ...postprocessing import bar_statistics
from ...prepared_query import PreparedQuery
from .._numerical_support import ArrayMember, NumericalEnsembleSupport
from .cache import (
    KVCacheEntry,
    LayerRepr,
    QuantizedKVCacheEntry,
    TabPFNCache,
)
from .model_input import copy_rows
from .v2_preprocessing.pipeline_interface import SharedColumnsTable


def _pack(cache):
    # Keep tensor fields visible to pytree staging, including quantization scales.
    entries = {}
    for i, entry in cache.kv.items():
        if isinstance(entry, QuantizedKVCacheEntry) and entry.projection_types is not None:
            entries[i] = dict(
                projections=entry.projections(),
                query_scale=entry.query_scale,
                source_dtype=entry.source_dtype,
            )
            continue
        fields = vars(entry).copy()
        if (
            isinstance(entry, QuantizedKVCacheEntry)
            and entry.key.dtype == torch.float8_e4m3fn
        ):
            # Byte views preserve E4M3 across pickle, CPU staging and older torch readers.
            for name in ("key", "value"):
                fields[name] = fields[name].view(torch.uint8)
        entries[i] = fields
    return {**vars(cache), "kv": entries}


def _unpack(tree, cache_type):
    def entry(fields):
        if isinstance(fields, tuple):  # Fitted dense caches saved before scale metadata.
            return KVCacheEntry(*fields)
        if "rows" in fields:
            return LayerRepr(**fields)
        if "projections" in fields:
            return QuantizedKVCacheEntry.from_projections(
                fields["projections"], fields["query_scale"], fields["source_dtype"]
            )
        entry_type = QuantizedKVCacheEntry if "key_scale" in fields else KVCacheEntry
        if entry_type is QuantizedKVCacheEntry and fields["key"].dtype == torch.uint8:
            fields = {
                **fields,
                **{k: fields[k].view(torch.float8_e4m3fn) for k in ("key", "value")},
            }
        return entry_type(**fields)

    return cache_type(**{**tree, "kv": {i: entry(kv) for i, kv in tree["kv"].items()}})


def _copy_columns(values, columns, dest):
    if isinstance(values, torch.Tensor):
        dest.copy_(values[:, columns])
    else:
        copy_rows(SharedColumnsTable.of(values)[:, columns], dest)


class TabPFNContext(NumericalEnsembleSupport):
    supports_query_windows = False  # Common views process one query batch at a time.
    cache_type = TabPFNCache

    @property
    def max_classes(self):
        return self.head.context_class_limit

    @torch.no_grad()
    def __init__(
        self, head, x, y, categorical_columns, *, cached, stream_from_cpu=False, cache_mode="kv"
    ):
        super().__init__(
            head, x, y, categorical_columns, permutations=head.config.permutations(), ddof=0
        )
        self.cache_mode = cache_mode
        if cached:
            self.fit_groups(
                self._groups(), self._build_cache, stream_from_cpu=stream_from_cpu
            )
            for view in self.views.values():
                view.X_transformed_ = None

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.members and isinstance(self.members[0], tuple):
            self.members = [ArrayMember(i, *member) for i, member in enumerate(self.members)]

    def _build_cache(self, group):
        support, labels = self._group_inputs(group, None, include_support=True)
        _, cache = self.head.encode_support(
            support.transpose(0, 1), labels.transpose(0, 1), cache_mode=self.cache_mode
        )
        self.cache_type = type(cache)
        return _pack(cache)

    def _chunks(self, query):
        # Each batch already respects the fitted query plan. The network chunks attention.
        if len(query):
            yield query

    def forward_group(self, group, views, state):
        x, labels = self._group_inputs(group, views, include_support=state is None)
        if state is None:
            return self.head.network(x, labels, self.head.task_type).transpose(0, 1)
        return self.head.decode_query(x.transpose(0, 1), (labels, _unpack(state, self.cache_type)))

    def _group_inputs(self, group, query, *, include_support):
        param = next(self.head.parameters())
        first = self.members[group[0]]
        n = len(self.labels) if include_support else 0
        prepared = isinstance(query, PreparedQuery)
        m = 0 if query is None else len(query if prepared else query[first.view_id])
        x = torch.empty(
            (n + m, len(group), len(first.columns)), dtype=param.dtype, device=param.device
        )
        for batch, i in enumerate(group):
            member = self.members[i]
            method, cols = member.view_id, member.columns
            if n:
                _copy_columns(self.views[method].X_transformed_, cols, x[:n, batch])
            if prepared:
                x[n:, batch].copy_(query.values[i])
            elif m:
                _copy_columns(query[method], cols, x[n:, batch])
        y = self._group_labels(group).T.contiguous().to(param)
        return x, y

    def cache_blocks(self):
        for group, tree in self.resident_groups(self._groups()):
            yield CacheBlock("tabpfn_kv", tree, tuple(group))

    def _bucket_statistics(self, groups, levels):
        # TabPFN's softmax temperature calibrates the classifier only.
        return (bar_statistics(z, self.head.context_borders, levels) for z in groups)

    def _restore_statistics(self, stats, *, tensor=False):
        # Match NumPy's float64 target restoration even for large target offsets.
        values = stats.double() if tensor else stats.cpu().numpy()
        return values * self.scale + self.center
