"""Prepare support views, replay each group and restore the original target order."""

from contextlib import nullcontext

import numpy as np
import torch
from torch.utils._pytree import tree_map

from ..._cgroup_memory import host_memory_budget
from ..._projection import projection_enabled
from ...batching import QueryWindow, query_window_size, request_batch_rows, workspace_budget
from ...callbacks import inner_member, observe_members, observing_members, requesting_logits, retain_logits
from ...context import CacheBlock, MemberBatchContext, PreparedContext
from ...modeling_outputs import fitted_tensor_output
from ...postprocessing import classification_probabilities, mean_members
from ...preprocessing.columns import categorical_columns
from ...preprocessing.context import explicit_member_rows, member_context_indices
from ...task import ClassificationPrediction, TabSchema, context_labels, regression_targets
from .recipe import Ensemble


class EXAONETabularV15Context(MemberBatchContext):
    def __init__(self, head, schema, frame, labels):
        self.head = head
        self.schema = schema
        config = head.config
        device = next(head.parameters()).device
        self.classes = None
        if head.task == "classification":
            self.classes, labels = np.unique(labels, return_inverse=True)
        self.count = 0 if self.classes is None else len(self.classes)
        self.rows = min(len(frame), config.max_context)
        self.ensembles = []
        self.groups = []
        # Sampling spans both statistical groups. Group seeds still determine
        # the release feature views, class shifts and target signs.
        samples = None
        if config.context_sampling != "native" or explicit_member_rows():
            samples = member_context_indices(
                len(frame), config.num_estimators, max_context=config.max_context, seed=config.seed,
                labels=labels if self.count else None, strategy=config.context_sampling,
            )
            if samples is not None:
                self.rows = len(samples[0])
        size = config.ensemble_group_size
        self.max_query_group_size = min(config.member_batch_size, size)
        for index, offset in enumerate(range(0, config.num_estimators, size)):
            ensemble = Ensemble(
                frame, schema, labels, self.count, config, config.group_views(offset),
                (config.seed + index) % (1 << 63), device,
                positions=None if samples is None else samples[offset:offset + size],
            )
            self.ensembles.append(ensemble)
            units = [(i, word) for i, member in enumerate(ensemble.members)
                     for word in range(1 if member.codes is None else len(member.codes))]
            step = self.max_query_group_size
            self.groups.extend((index, units[i:i + step]) for i in range(0, len(units), step))
        self.member_features = tuple(len(m.order) for group in self.ensembles for m in group.members)

    @property
    def supports_query_windows(self):
        return self.cache is not None

    def _compact_cache(self, device, stream_from_cpu):
        # Budget for the resident cache and its copy during pinning or serialization.
        # Include extra passes for multiclass codes, not just the ensemble size.
        config = self.head.config
        count = sum(len(units) for _, units in self.groups)
        width = max(self.member_features)
        elements = config.depth * config.summaries * width * config.width
        elements += config.context_depth * self.rows * config.context_width
        statistics = (1 + 3 * min(self.rows, 8192)) * width * 4
        budget = host_memory_budget() // 2
        if device.type == "cuda" and not stream_from_cpu:
            budget = min(budget, workspace_budget(device, None))
        return count * (elements * (2 if device.type == "cuda" else 4) + statistics) > budget

    def build_cache(self, stream_from_cpu):
        network = self.head.network
        device = next(network.parameters()).device

        compact = self._compact_cache(device, stream_from_cpu)

        def encode(group):
            index, units = group
            x, y, flags = self.ensembles[index].inputs(units, self.count, device)
            return self.head.encode_support(x, y, flags, compact=compact)

        # Keep small groups on the ordinary prefetch path. Larger layer stacks
        # share two transfer buffers instead of filling two whole GPU groups.
        layer_bytes = self.rows * self.max_query_group_size * len(network.context) * self.head.config.context_width * 2
        streamed = not compact and layer_bytes >= 64 << 20 and self.head.config.cache_traversal == "member_first"
        self.fit_groups(
            self.groups, encode, stream_from_cpu=stream_from_cpu,
            layer_key="layers" if streamed else None,
        )
        for ensemble in self.ensembles:
            ensemble.release()
        return "repr"

    @staticmethod
    def split_query_group(group, state, limit):
        # All tensors are member-major. Column summaries fold features into axis 0.
        index, units = group
        for start in range(0, len(units), limit):
            stop = min(start + limit, len(units))

            def select(tensor):
                if not isinstance(tensor, torch.Tensor):
                    return tensor
                stride = tensor.shape[0] // len(units)
                return tensor[start * stride:stop * stride]

            yield (index, units[start:stop]), tree_map(select, state)

    def cache_blocks(self):
        for (index, units), state in self.resident_groups(self.groups):
            offset = index * len(self.ensembles[0].members)
            members = tuple(dict.fromkeys(i + offset for i, _ in units))
            yield CacheBlock("cell_statistics", (state["stats"], state["flags"], state["scale"]), members)
            if "context_rows" in state:
                yield CacheBlock("context_rows", state["context_rows"], members)
            for key, component in (("columns", "column_representation"), ("layers", "row_representation")):
                for layer, tensor in enumerate(state.get(key, ())):
                    yield CacheBlock(component, tensor, members, layer)

    def _scores(self, frame):
        device = next(self.head.parameters()).device
        views = [group.transform.apply(frame, device) for group in self.ensembles]

        limit = request_batch_rows() or len(frame)
        window = limit
        if self.cache is not None and len(frame) > limit and projection_enabled():
            # Retain row embeddings, never the full cell grids of other batches.
            per_row = 4 * self.max_query_group_size * self.head.config.context_width
            window = query_window_size(limit, per_row, device=device)

        def score(output):
            result = output.float()
            return result[..., :self.count] if self.count else result.mean(-1)

        def prepare(group, state):
            index, units = group
            ensemble = self.ensembles[index]
            if state is None:
                support, labels, flags = ensemble.inputs(units, self.count, device)

            def features(section):
                current = views[index][:, :, section]
                return torch.stack([ensemble.members[i].features(current) for i, _ in units])

            def decode(section):
                if state is None:
                    return score(self.head(torch.cat((support, features(section)), dim=1), labels, flags))
                slices = QueryWindow(section.start, section.stop, limit)
                parts = [score(out) for out in self.head.decode_batches(map(features, slices), state)]
                return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

            return decode

        batches = self.predict_groups(
            self.groups, prepare, rows=len(frame), batch_rows=window, device=device, row_axis=1,
        )
        for batch in batches:
            yield from batch.unbind(0)

    @torch.no_grad()
    def _run(self, query):
        frame = self.schema.align(query, preserve_tensor=True)
        if not len(frame):
            return np.empty((0, self.count) if self.count else (0,), dtype=np.float32)
        return self._pool(frame).cpu().numpy()

    def predict_tensor(self, query):
        frame = self.schema.tensor_query(query)
        return fitted_tensor_output(self._pool(frame), self.classes)

    def _pool(self, frame):
        scores = self._scores(frame)
        policy = self.head.config.output_policy
        groups = []
        observed = [] if observing_members() and len(self.ensembles) > 1 else None
        for ensemble in self.ensembles:
            values = []
            for member in ensemble.members:
                value = next(scores)
                if self.count:
                    if member.codes is not None:
                        if requesting_logits():
                            raise NotImplementedError("Class codes do not expose a single raw logit axis")
                        # Each code word singles out nine classes and pools the rest.
                        codes = member.codes.to(value.device)
                        logits = torch.stack([value, *(next(scores) for _ in range(len(codes) - 1))])
                        logp = torch.nn.functional.pad(logits.log_softmax(-1)[..., :-1], (0, 1))
                        picked = logp.gather(2, codes[:, None].expand(-1, len(frame), -1))
                        value = picked.sum(0) / (codes != 9).sum(0)
                    value = value.roll(member.offset, -1)
                else:
                    value = value * member.scale + ensemble.center
                values.append(value)
            values = torch.stack(values)
            if observed is not None:
                observed.append(values)
            with inner_member() if observed is not None else nullcontext():
                if self.count:
                    groups.append(classification_probabilities(values, policy))
                else:
                    groups.append(mean_members(
                        values, policy.trim_fraction, reducer=policy.member_reducer, kind="mean",
                    ))
        # Finish the final staged group before leaving the request.
        next(scores, None)
        if observed is not None:
            # Statistical groups pool independently but share one member axis.
            values = torch.cat(observed)
            if self.count and not policy.average_logits:
                retain_logits(values)
                observe_members((values / policy.temperature).softmax(-1), "probabilities")
            else:
                observe_members(values, "logits" if self.count else "mean")
        return torch.stack(groups).mean(0)

    def predict(self, query):
        result = self._run(query)
        return ClassificationPrediction(result, self.classes.copy()) if self.count else result

    def predict_point(self, query):
        return self._run(query)


def prepare_support(head, x, y, categorical):
    schema, frame = TabSchema.fit(x, categorical, preserve_tensor=True)
    if categorical is None:
        schema, _ = TabSchema.fit(x, categorical_columns(frame), preserve_tensor=True)
    target = context_labels if head.task == "classification" else regression_targets
    state = EXAONETabularV15Context(head, schema, frame, target(y, len(frame)))
    return PreparedContext(state, owner=head, rows=state.rows, kind="support")
