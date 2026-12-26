"""Serve FTFM classification with fitted table recipes and model-owned KV."""

from dataclasses import dataclass

import numpy as np
import torch

from ...callbacks import observe_members
from .._table_views import with_table_views
from ...context import CacheBlock, MemberBatchContext, PreparedContext
from ...member_cache import MemberBatchCache
from ...modeling_outputs import fitted_tensor_output
from ...postprocessing import classification_probabilities, numpy_classification_probabilities, numpy_softmax
from ...processing_config import PostprocessingConfig
from ...tab_tensor import is_cuda_table
from ...task import ClassificationPrediction, TabSchema, context_labels
from .recipe import MemberView, TabEncoder, make_codebook, view_specs


@dataclass
class PlannedMember:
    word: int
    view: MemberView


class TabContext(MemberBatchContext):
    def __init__(self, model, schema, classes, encoder, members, codebook, cache, support, targets):
        self.model = model
        self.schema = schema
        self.classes = classes
        self.encoder = encoder
        self.members = members
        self.member_features = tuple(len(member.view.columns) for member in members)
        self.codebook = codebook
        self.cache = cache
        self.support = support
        self.targets = targets

    def cache_blocks(self):
        if self.cache is not None:
            for index, batch in enumerate(self.cache.resident_batches()):
                yield CacheBlock("kv", batch, members=(index,))

    def _fit_member(self, member):
        y = self.targets if self.codebook is None else self.codebook[member.word, self.targets]
        return _fit(self.model, member.view, self.support, y)

    @torch.inference_mode()
    def predict(self, x_query, *, query_batch_size=None):
        frame = self.schema.align(x_query, preserve_tensor=True)
        n_classes = len(self.classes)
        if not len(frame):
            return ClassificationPrediction(np.empty((0, n_classes), np.float32), self.classes.copy())
        if query_batch_size is None:
            query_batch_size = self.model.config.max_query_rows
        if query_batch_size < 1:
            raise ValueError("FTFM query_batch_size must be positive")
        if is_cuda_table(frame):
            values = self._scores(self.encoder.transform_tensor(frame), query_batch_size).cpu().numpy()
        else:
            values = self._scores(self.encoder.transform(frame), query_batch_size)
        return ClassificationPrediction(values, self.classes.copy())

    def predict_tensor(self, x_query):
        if self.cache is None:
            raise ValueError("FTFM tensor queries require a cached fit")
        x = self.encoder.transform_tensor(self.schema.tensor_query(x_query))
        return fitted_tensor_output(self._scores(x, self.model.config.max_query_rows), self.classes)

    def _scores(self, x, query_batch_size):
        tensor = isinstance(x, torch.Tensor)
        param = next(self.model.parameters())
        active = []
        words = []
        members_per_word = len(self.members) // (1 if self.codebook is None else len(self.codebook))

        def prepare(member, state):
            state = state if state is not None else self._fit_member(member)
            view = member.view
            query = view.transform(x)

            def decode(rows):
                inputs = torch.as_tensor(query[rows]).to(param)[None]
                scores = self.model.decode_query(inputs, state)[0].float()
                if not tensor:
                    scores = scores.cpu().numpy()
                return scores[:, view.label_order]

            return decode

        for scores in self.predict_groups(
            self.members, prepare, rows=len(x), batch_rows=query_batch_size, device=param.device
        ):
            active.append(scores)
            if len(active) == members_per_word:
                policy = self.model.config.postprocessing
                if tensor:
                    words.append(classification_probabilities(torch.stack(active), policy or PostprocessingConfig()))
                elif policy is None:
                    if self.codebook is None:
                        observe_members(active, "logits")
                    words.append(numpy_softmax(np.stack(active).mean(axis=0)))
                else:
                    words.append(numpy_classification_probabilities(active, policy))
                active.clear()

        if self.codebook is None:
            return words[0]
        scores = 0
        for word, probabilities in zip(self.codebook, words, strict=True):
            logp = (probabilities.double().clamp_min(1e-12).log() if tensor
                    else np.log(np.clip(probabilities.astype(np.float64), 1e-12, None)))
            scores = scores + logp[:, word]
        scores = scores / len(words)
        return scores.softmax(-1) if tensor else numpy_softmax(scores)


def _fit(model, view, support, labels):
    param = next(model.parameters())
    support = torch.from_numpy(view.transform(support)).to(param)[None]
    labels = torch.as_tensor(view.label_order[labels], device=param.device)[None]
    return model.encode_support(support, labels)


@torch.no_grad()
@with_table_views
def prepare_table(model, x_context, y_context, *, categorical_columns=None, cache=True,
                  stream_from_cpu=False, recipe="official"):
    if recipe != "official":
        raise ValueError(f"FTFM has no {recipe!r} table recipe")
    if stream_from_cpu and not cache:
        raise ValueError("FTFM can only stream a fitted KV cache")
    schema, frame = TabSchema.fit(x_context, categorical_columns, preserve_tensor=True)
    classes, targets = np.unique(context_labels(y_context, len(frame)), return_inverse=True)
    encoder = TabEncoder(frame, schema.categorical)
    support = encoder.transform(frame)
    config = model.config
    capacity = config.max_classes
    codebook = make_codebook(len(classes), capacity) if len(classes) > capacity else None
    member_cache = MemberBatchCache(stream_from_cpu=stream_from_cpu) if cache else None
    members = []
    n_words = 1 if codebook is None else len(codebook)
    for word in range(n_words):
        label_count = len(classes) if codebook is None else capacity
        seed = config.seed if codebook is None else config.seed + 7919 * (word + 1)
        labels = targets if codebook is None else codebook[word, targets]
        specs = view_specs(support.shape[1], label_count, config.num_estimators, seed)
        for index, spec in enumerate(specs):
            view = MemberView.fit(spec, support, encoder, seed, index)
            members.append(PlannedMember(word, view))
            if member_cache is not None:
                member_cache.append(_fit(model, view, support, labels))

    state = TabContext(
        model, schema, classes, encoder, tuple(members), codebook, member_cache,
        None if cache else support, None if cache else targets,
    )
    return PreparedContext(state, kind="kv" if cache else "support", rows=len(frame), owner=model)
