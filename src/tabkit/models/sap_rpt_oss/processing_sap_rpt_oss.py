"""SAP-RPT-OSS semantic table encoding, support sampling, and task decoding."""

from math import ceil

import numpy as np
import pandas as pd
import torch

from ...callbacks import observe_members
from ...context import CacheBlock, MemberBatchContext, PreparedContext
from ...modeling_outputs import fitted_tensor_output
from ...postprocessing import classification_probabilities, mean_array_members, mean_members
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

    @torch.no_grad()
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
        stats = {} if build else None
        data, _, classes = tokenizer(
            x_train, y_train, x_test, y_test, self.head.task, numeric_stats=stats,
        )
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
                state = {"columns": columns, "layers": net.encode_support(rows, not categorical)}
                # Keep the tokenizer's fitted order, clipping and semantic column vectors.
                if stats and len(stats) + 1 == len(rows["column_embeddings"]):
                    positions = pd.Index(self.renamed_columns).get_indexer(list(stats))
                    state["numeric"] = {
                        "positions": tuple(positions.tolist()),
                        "stats": torch.tensor(list(stats.values()), dtype=torch.float64, device=param.device),
                        "embeddings": rows["column_embeddings"],
                        "mask": mask[:len(support)].clone(),
                    }
                    if categorical:
                        state["numeric"]["classes"] = torch.as_tensor(
                            np.searchsorted(self.classes, classes), device=param.device,
                        )
                    else:
                        _, center, scale = tokenizer.standard_scale_column(y_train, y_test)
                        state["numeric"]["target"] = (center.to(param.device), scale.to(param.device))
                return state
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
        return logits

    def predict_tensor(self, x_query):
        """Replay a numerical table with its fitted column and class embeddings."""
        query = self.schema.tensor_query(x_query)
        if self.cache is None or not query.is_numerical:
            raise ValueError("SAP-RPT-OSS tensor queries require a cached numerical table")
        device = next(self.head.parameters()).device
        regression = self.classes is None

        def prepare(bag, state):
            if "numeric" not in state:
                raise ValueError("SAP-RPT-OSS tensor queries require numerical support columns")
            meta = state["numeric"]
            names = [query.columns[i] for i in meta["positions"]]
            values = query.numeric_values(names, dtype=torch.float64).to(device)
            fill, lo, hi, center, scale = meta["stats"].unbind(1)

            def decode(rows):
                x = values[rows]
                x = torch.where(x.isfinite(), x, fill).clamp(lo, hi)
                x = ((x - center) / scale).float()
                inputs = self.head._numeric_inputs(x, x.new_empty(0), column_embeddings=meta["embeddings"])
                output = self.head.network.decode_query(inputs, regression, state["layers"], meta["mask"])
                if regression:
                    mean, std = meta["target"]
                    return (output.flatten() * std + mean).float()
                order = meta["classes"]
                logits = x.new_full((len(x), len(self.classes)), -torch.inf)
                return logits.index_copy(1, order, output[:, :len(order)].float())

            return decode

        with torch.autocast(device.type, enabled=False):
            members = torch.stack(list(self.predict_groups(
                range(self._member_count()), prepare,
                rows=len(query), batch_rows=self.chunk_size, device=device,
            )))
            policy = self.head.config.output_policy
            if regression:
                scores = mean_members(members, policy.trim_fraction, reducer=policy.member_reducer, kind="mean")
            else:
                scores = self._probabilities(members)
            return fitted_tensor_output(scores, self.classes)

    def _probabilities(self, members):
        policy = self.head.config.output_policy
        scores = classification_probabilities(members, policy)
        # Disjoint bags can leave every pooled class logit at -inf.
        if policy.average_logits and not torch.isfinite(scores).all():
            raise ValueError("SAP-RPT-OSS bags have no class in common. Use average_logits=False.")
        return scores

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
            policy = self.head.config.output_policy
            if categorical:
                return self._probabilities(torch.stack(per_member)).numpy()
            if policy.trim_fraction or policy.member_reducer:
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
