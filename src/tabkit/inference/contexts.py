"""Independent support selection outside a model family's member schedule."""

from copy import copy
from dataclasses import replace

import numpy as np
import torch

from ..modeling_outputs import align_fitted_classes, fitted_tensor_output
from ..selection import context_selections, selector_config
from ..task import RegressionPrediction
from .table import TabInference


class ContextEnsemble(TabInference):
    """Each support owns its transforms, target coordinates and prepared state."""

    def __init__(self, task, count, **options):
        super().__init__(task, **options)
        if self.params.get("context_selector") is None:
            raise ValueError("num_contexts > 1 requires a sampling context_selector")
        self.recipe["num_contexts"] = count
        policies = context_selections(self.params["context_selector"], count, self.seed)
        self._tables = tuple(TabInference(task, **options) for _ in range(count))
        for table, (selector, seed) in zip(self.tables, policies, strict=True):
            policy = selector_config(selector)
            table.params["context_selector"] = table.recipe["context_selector"] = policy
            table.selection_seed = seed

    @property
    def tables(self):
        return self._tables

    @property
    def head(self):
        # Portable exports store one copy of the common network weights.
        return self.tables[0].head

    @property
    def context(self):
        return None

    @property
    def fitted(self):
        raise NotImplementedError("Use context_estimators_ for context-specific inputs or readouts")

    def context_indices(self):
        return tuple(table.context_indices() for table in self.tables)

    def info(self):
        parts = [table.info() for table in self.tables]
        return {
            **parts[0],
            "num_contexts": len(parts),
            "context_rows": tuple(part["context_rows"] for part in parts),
            "effective_members": sum(part["effective_members"] for part in parts)
            if all(part["effective_members"] is not None for part in parts) else None,
            "query_stages": (),
            "contexts": parts,
        }

    def with_output_transform(self, name):
        view = copy(self)
        view.params = {**self.params, "output_transform": name}
        view.recipe = {**self.recipe, "output_transform": name}
        view._tables = tuple(table.with_output_transform(name) for table in self.tables)
        return view

    def predict_proba(self, frame):
        # Each table has already aligned missing classes to the full fit vocabulary.
        return np.mean([table.predict_proba(frame) for table in self.tables], axis=0)

    def predict(self, frame):
        return np.mean([table.predict(frame) for table in self.tables], axis=0)

    def predict_distribution(self, frame, levels):
        from ..ensemble import mix_distributions

        predictions = [table.predict_distribution(frame, levels) for table in self.tables]
        law = mix_distributions(predictions)
        mean = np.mean([p.mean for p in predictions], axis=0)
        return RegressionPrediction(mean, law.quantile(levels), levels, distribution=law)

    def predict_tensor(self, frame, *, logits=False, members=False, embeddings=False):
        if members or logits:
            raise NotImplementedError("Read raw member scores and logits via context_estimators_")
        outputs = [table.predict_tensor(frame, embeddings=embeddings) for table in self.tables]
        if self.task == "classification":
            scores = [
                align_fitted_classes(out.scores, out.classes, self.num_classes) for out in outputs
            ]
            classes = np.arange(self.num_classes)
        else:
            scores = [out.scores for out in outputs]
            classes = None
        result = fitted_tensor_output(torch.stack(scores).mean(0), classes)
        if embeddings:
            rows = torch.stack([out.row_embeddings for out in outputs]).mean(0)
            result = replace(result, row_embeddings=rows)
        return result

    def get_embeddings(self, frame, *, layer, return_members):
        parts = [
            table.get_embeddings(frame, layer=layer, return_members=return_members)
            for table in self.tables
        ]
        return np.concatenate(parts) if return_members else np.mean(parts, axis=0)

    def predict_members(self, frame, classes):
        raise NotImplementedError("Read per-context member outputs via context_estimators_")

    def attention_readout(self, frame, *, layer, average):
        raise NotImplementedError("Read attention for each support via context_estimators_")
