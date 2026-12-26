"""Treat different columns of one reference table as supervised targets."""

import pandas as pd
from sklearn.base import clone

from .estimator import NativeTabEstimator
from .inference.presets import inference_preset
from .tab_tensor import TabTensor
from .task import TabSchema


def _bind_checkpoint(model):
    """Resolve a shared release once per task, still checking files on every load."""
    if not isinstance(model, NativeTabEstimator):
        return
    options = model.options
    preset = inference_preset(options.get("model_name", model.model_name))
    if preset.checkpoint_depends_on_shape or options.get("pretrained_dir") is not None:
        return
    path = preset.resolve_checkpoint(
        model.task,
        weights=options.get("weights"),
        **{k: options[k] for k in preset.weight_resolver_options if k in options},
    )
    options["weights"] = path


class TabConditionalPredictor:
    """Prepare independent column conditionals from a snapshot of a reference table.

    Categorical targets use the classifier, other targets use the regressor.
    Only rows with an observed target enter that fit. The supplied estimators
    are templates and keep any existing fitted context.
    """

    def __init__(
        self, reference, *, classifier=None, regressor=None, categorical_columns=None,
        conditioning_fill=None,
    ):
        if classifier is None and regressor is None:
            raise ValueError("Provide a classifier, a regressor, or both")
        for model, task in ((classifier, "classification"), (regressor, "regression")):
            if model is not None and model.task != task:
                raise ValueError(f"Expected a {task} model")
        self.schema, frame = TabSchema.fit(
            reference, categorical_columns,
            preserve_tensor=isinstance(reference, TabTensor) and conditioning_fill is None,
        )
        self._reference = frame.copy()
        self._conditioning_fill = conditioning_fill
        self._models = {
            model.task: clone(model) for model in (classifier, regressor) if model is not None
        }
        self._bound = set()

    @classmethod
    def from_name(cls, name, reference, *, categorical_columns=None, **options):
        """Use one model family for its supported tasks. Default to single-use fits."""
        from .auto import AutoModel
        from .catalog import model_info

        info = model_info(name)
        if info["native"]:
            options.setdefault("cache_context", options.get("cache_device") is not None)
        models = {task: AutoModel.from_name(name, task=task, **options) for task in info["tasks"]}
        return cls(
            reference,
            classifier=models.get("classification"),
            regressor=models.get("regression"),
            categorical_columns=categorical_columns,
        )

    def _columns(self, target, given):
        if target not in self.schema.columns:
            raise ValueError(f"Unknown target column {target!r}")
        if given is None:
            given = [c for c in self.schema.columns if c != target]
        elif pd.api.types.is_scalar(given):
            given = [given]
        columns = list(given)
        if not columns:
            raise ValueError("A conditional fit requires at least one conditioning column")
        if target in columns:
            raise ValueError("The target cannot be a conditioning column")
        if len(set(columns)) != len(columns) or not set(columns).issubset(self.schema.columns):
            raise ValueError("Expected distinct conditioning columns from the reference table")
        return columns

    def _model(self, target):
        classification = target in self.schema.categorical
        model = self._models.get("classification" if classification else "regression")
        if model is None:
            role = "classifier" if classification else "regressor"
            raise ValueError(f"Column {target!r} requires a {role}")
        return model

    def prepare_context(self, target, *, given=None):
        """Fit once for repeated queries containing exactly the conditioning columns."""
        columns = self._columns(target, given)
        return self._prepare(self._model(target), target, columns)

    def _prepare(self, model, target, columns):
        table = self._reference
        labels = table.series(target).rename(target) if isinstance(table, TabTensor) else table[target]
        observed = labels.notna()
        if not observed.any():
            raise ValueError(f"No observed targets for column {target!r}")
        if model.task not in self._bound:
            _bind_checkpoint(model)
            self._bound.add(model.task)
        if isinstance(table, TabTensor):
            features = table.select_columns(columns)
            if not observed.all():
                features = features[observed.to_numpy(copy=True)].remove_unused_categories()
        else:
            features = table.loc[observed, columns]
            if self._conditioning_fill is not None:
                # Never use imputed targets to fit their own conditional.
                features = features.fillna(self._conditioning_fill)
        categorical = [
            c if self.schema.named else i
            for i, c in enumerate(columns)
            if c in self.schema.categorical
        ]
        return model.prepare_context(
            features if self.schema.named else features.to_numpy(),
            labels.loc[observed],
            categorical_columns=categorical,
        )

    def _predict(self, X, target, given, *, point):
        columns = self._columns(target, given)
        if isinstance(X, TabTensor):
            query = X.select_columns(columns)
            if not self.schema.named:
                query = query.to_pandas()
        elif isinstance(X, pd.DataFrame):
            if not X.columns.is_unique or not set(columns).issubset(X.columns):
                raise ValueError("Query must include the conditioning columns exactly once")
            query = X.loc[:, columns]
        else:
            query = self.schema.align(X).loc[:, columns]
        if not self.schema.named:
            query = query.to_numpy()
        model = self._model(target)
        if not point and model.task == "regression" and not model.supports_distribution:
            raise ValueError("This regressor has no predictive distribution. Use predict instead.")
        with self._prepare(model, target, columns) as context:
            return context.predict_point(query) if point else context.predict(query)

    def predict(self, X, *, target, given=None):
        """Predict an original class label or a numerical point per query."""
        return self._predict(X, target, given, point=True)

    def predict_distribution(self, X, *, target, given=None):
        """Predict a distribution for each query using a fresh, short-lived context."""
        return self._predict(X, target, given, point=False)
