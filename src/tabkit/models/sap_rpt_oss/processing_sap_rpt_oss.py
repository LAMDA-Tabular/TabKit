"""SAP-RPT-OSS semantic table encoding, support sampling, and task decoding."""

from math import ceil

import numpy as np
import pandas as pd
import torch

from ...callbacks import observe_members
from ...context import CacheBlock, MemberBatchContext, PreparedContext
from ...postprocessing import mean_array_members, mean_members, normalize_member_probabilities
from ...task import ClassificationPrediction, TabSchema, context_labels, regression_targets
from .data.sentence_embedder import SentenceEmbedder
from .data.tokenizer import Tokenizer
from .inference import MINILM_REVISION


class SAPRPTSupport(MemberBatchContext):
    def __init__(self, head, schema, frame, labels, target_name, chunk_size):
        self.cache = None
        self.head = head
        self.schema = schema
        self.frame = frame.reset_index(drop=True).copy()
        self.target_name = target_name
        self.renamed_columns = list(self.frame.columns)
        if target_name in self.renamed_columns:
            replacement = f"{target_name}_"
            while replacement in self.renamed_columns:
                replacement += "_"
            self.renamed_columns[self.renamed_columns.index(target_name)] = replacement
        self.frame.columns = self.renamed_columns
        self.targets = pd.Series(labels, name=target_name)
        self.classes = np.unique(labels) if head.task == "classification" else None
        self.chunk_size = chunk_size
        self.tokenizer = None
        self._tokenizer()

    def _tokenizer(self):
        if self.tokenizer is None:
            config = self.head.config
            device = next(self.head.parameters()).device
            encoder = SentenceEmbedder(
                Tokenizer.sentence_embedding_model_name,
                device=device,
                source=config.text_encoder_path,
                revision=None if config.text_encoder_path else MINILM_REVISION,
            )
            self.tokenizer = Tokenizer(
                regression_type="l2", classification_type="cross-entropy",
                random_seed=config.label_seed, num_regression_bins=16, is_valid=True,
                sentence_embedder=encoder,
            )
        return self.tokenizer

    def cache_blocks(self):
        if self.cache is not None:
            for i, tree in enumerate(self.cache.resident_batches()):
                yield CacheBlock("cross_row_repr", tree, (i,))

    def move_cache(self, device):
        super().move_cache(device)
        self.tokenizer = None

    def _support(self, bag):
        config = self.head.config
        limit = config.max_context_size
        rows = len(self.frame)
        support = self.frame
        targets = self.targets
        if config.auto_bagging and rows > limit:
            members = min(16, ceil(rows / limit))
            start = int((rows - limit) / (members - 1) * bag)
            selected = np.random.RandomState(config.seed).permutation(rows)[start:start + limit]
            support = support.iloc[selected]
            targets = targets.iloc[selected]
        elif rows > limit or (rows == limit and not config.auto_bagging and config.num_estimators > 1):
            support = support.sample(limit, replace=False, random_state=config.seed + bag)
            targets = targets.loc[support.index]
        return support, targets

    def _member_count(self):
        config = self.head.config
        if len(self.frame) < config.max_context_size:
            return 1
        if config.auto_bagging:
            return min(16, ceil(len(self.frame) / config.max_context_size))
        return config.num_estimators

    @torch.inference_mode()
    def build_cache(self, stream_from_cpu):
        sample = self.frame.iloc[:1]
        device = next(self.head.parameters()).device

        def encode(bag):
            support, _ = self._support(bag)
            if self.head.config.drop_constant_columns and (support.nunique() <= 1).any():
                return None
            return self._run_member(sample, bag, build=True)

        with torch.autocast(device.type, enabled=False):
            cached = self.fit_groups(
                range(self._member_count()), encode, stream_from_cpu=stream_from_cpu
            )
        if cached:
            self.member_features = (min(499, self.frame.shape[1]),) * self._member_count()
        return "repr" if cached else "support"

    def _run_member(self, query, bag, *, build=False, cached=None):
        config = self.head.config
        support, targets = self._support(bag)
        joined = pd.concat((support, query), ignore_index=True)
        if config.drop_constant_columns:
            joined = joined.loc[:, joined.nunique() != 1]
        if joined.shape[1] > 499:
            joined = joined.sample(499, axis=1, random_state=config.seed + bag, replace=False)
        x_train, x_test = joined.iloc[:len(support)], joined.iloc[len(support):]
        y_train = targets.reset_index(drop=True).to_frame()
        y_test = pd.Series(targets.iloc[0], index=x_test.index, name=self.target_name).to_frame()
        tokenizer = self._tokenizer()
        data, _, classes = tokenizer(x_train, y_train, x_test, y_test, self.head.task)
        param = next(self.head.parameters())
        categorical = self.classes is not None
        inputs = {
            key: value.to(device=param.device, dtype=param.dtype)
            if categorical and value.dtype == torch.float32 else value.to(param.device)
            for key, value in data.items()
        }
        mask = inputs["target"] <= -99
        columns = tuple(zip(joined.columns, map(str, joined.dtypes), strict=True))
        if build or (cached is not None and cached["columns"] == columns):
            net = self.head.network
            # Column embeddings are shared, all other tokenizer tensors have a row axis.
            cut = slice(0, len(support)) if build else slice(len(support), None)
            rows = {k: v if k == "column_embeddings" else v[cut] for k, v in inputs.items()}
            if build:
                return {"columns": columns, "layers": net.encode_support(rows, not categorical)}
            output = net.decode_query(rows, not categorical, cached["layers"], mask[:len(support)])
            mask = mask[cut]
        else:
            output = self.head(inputs)
        if not categorical:
            _, center, scale = tokenizer.standard_scale_column(y_train, y_test)
            return (output[mask].reshape(-1) * scale + center).cpu().float().numpy()
        order = np.searchsorted(self.classes, classes)
        logits = torch.full((len(query), len(self.classes)), -torch.inf, dtype=torch.float32)
        logits[:, order] = output[mask, :len(classes)].cpu().float()
        policy = self.head.config.postprocessing
        if policy is not None:
            logits = logits / policy.temperature
            if policy.average_logits:
                return logits
        return logits.softmax(dim=-1)

    @torch.inference_mode()
    def _run(self, x_query):
        query = self.schema.align(x_query).reset_index(drop=True).copy()
        query.columns = self.renamed_columns
        categorical = self.classes is not None
        if not len(query):
            return np.empty((0, len(self.classes)) if categorical else (0,), dtype=np.float32)
        device = next(self.head.parameters()).device
        with torch.autocast(device.type, enabled=False):
            def prepare(bag, state):
                return lambda rows: self._run_member(query.iloc[rows], bag, cached=state)

            per_member = list(self.predict_groups(
                range(self._member_count()), prepare,
                rows=len(query), batch_rows=self.chunk_size, device=device,
            ))
            policy = self.head.config.postprocessing
            if categorical:
                reducer = policy.member_reducer if policy is not None else None
                scores = mean_members(torch.stack(per_member), reducer=reducer,
                                      kind="logits" if policy is not None and policy.average_logits else "probabilities")
                if policy is not None and policy.average_logits:
                    # Absent classes carry -inf. Disjoint bags have no defined
                    # geometric mean and a softmax would silently produce NaNs.
                    if torch.isneginf(scores).all(dim=-1).any():
                        raise ValueError(
                            "SAP-RPT-OSS bags have no class in common. Use average_logits=False."
                        )
                    scores = scores.softmax(-1)
                elif reducer is not None:
                    scores = normalize_member_probabilities(scores)
                return scores.numpy()
            if policy is not None and (policy.trim_fraction or policy.member_reducer):
                return mean_array_members(
                    per_member, policy.trim_fraction, reducer=policy.member_reducer, kind="mean"
                )
            observe_members(per_member, "mean")
            return np.mean(per_member, axis=0)

    def predict(self, x_query):
        output = self._run(x_query)
        return ClassificationPrediction(output, self.classes.copy()) if self.classes is not None else output

    def predict_point(self, x_query):
        return self._run(x_query)


def prepare_support(head, x, y, categorical_columns, recipe, query_chunk_size):
    if recipe != "official":
        raise ValueError(f"Unknown SAP-RPT-OSS recipe {recipe!r}")
    schema, frame = TabSchema.fit(x, categorical_columns)
    labels = (
        context_labels(y, len(frame)) if head.task == "classification"
        else regression_targets(y, len(frame))
    )
    target_name = (0 if y.name is None else y.name) if isinstance(y, pd.Series) else "TARGET"
    chunk_size = head.config.query_chunk_size if query_chunk_size is None else query_chunk_size
    if chunk_size < 1:
        raise ValueError("SAP-RPT-OSS query chunk size must be positive")
    state = SAPRPTSupport(head, schema, frame, labels, target_name, chunk_size)
    return PreparedContext(state, owner=head, rows=len(frame), kind="support")
