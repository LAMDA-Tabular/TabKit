"""Bind the released TabDPT v1.1 table recipe to the library's fitted network."""

import torch

from .._tabdpt_shared.ensemble import FittedTabDPTRecipe, ensemble_probabilities
from .._tabdpt_shared.utils import flash_context
from .ensemble import TabDPTClassifier, TabDPTRegressor


class _ReleasedRecipe(FittedTabDPTRecipe):
    """Translate library options into the upstream predict-time hyperparameters."""

    estimator_class = None

    def __init__(self, config, network, **options):
        self.n_ensembles = config.num_estimators
        self.seed = config.seed
        self.context_size = options.get("context_size", config.context_size)
        self.temperature = float(options.get("temperature", config.temperature))
        self.permute_classes = bool(options.get("permute_classes", True))
        self.flash_enabled = options.get("use_flash", False)
        batch_size = options.get("inf_batch_size")
        self.estimator = self.estimator_class(
            model=network,
            normalizer=options.get("normalizer", "standard"),
            missing_indicators=options.get("missing_indicators", False),
            clip_sigma=options.get("clip_sigma", config.clip_sigma),
            feature_reduction=options.get("feature_reduction", "pca"),
            faiss_metric=options.get("faiss_metric", "l2"),
            device=str(options.get("device", next(network.parameters()).device)),
            inf_batch_size=None if batch_size is None else int(batch_size),
        )
        self.estimator.member_policy = config.postprocessing

    @property
    def use_flash(self):
        return self.flash_enabled and torch.device(self.estimator.device).type == "cuda"


class Classifier(_ReleasedRecipe):
    estimator_class = TabDPTClassifier

    @flash_context
    def predict_proba(self, frame):
        return ensemble_probabilities(
            self.estimator, self.encode(frame),
            _neighbor_cache={},
            n_ensembles=self.n_ensembles,
            temperature=self.temperature,
            context_size=self.context_size,
            permute_classes=self.permute_classes,
            seed=self.seed,
        )


class Regressor(_ReleasedRecipe):
    estimator_class = TabDPTRegressor

    @flash_context
    def predict(self, frame):
        return self.estimator.predict(
            self.encode(frame),
            n_ensembles=self.n_ensembles,
            context_size=self.context_size,
            seed=self.seed,
        )
