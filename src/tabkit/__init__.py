"""PyTorch models and table inference for tabular foundation models."""

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

from ._imports import lazy_exports
from .models.registry import EXPORTS as _MODEL_EXPORTS

if TYPE_CHECKING:
    # Keep public factory signatures visible to editors without eager imports.
    from .auto import (
        AutoConfig as AutoConfig,
        AutoModel as AutoModel,
        AutoModelForTabClassification as AutoModelForTabClassification,
        AutoModelForTabRegression as AutoModelForTabRegression,
    )
    from .estimator import NativeTabEstimator as NativeTabEstimator, TabEstimator as TabEstimator
    from .modeling_utils import TabModel as TabModel
    from .processing_config import (
        PostprocessingConfig as PostprocessingConfig,
        PreprocessingConfig as PreprocessingConfig,
        ProcessingRecipe as ProcessingRecipe,
    )
    from .weights import HubWeights as HubWeights

try:
    __version__ = version("tfmkit")
except PackageNotFoundError:
    __version__ = "0+unknown"


_MODULES = {
    "analysis": ("PredictionAnalysis", "analyze"),
    "plugins": ("list_plugins", "load_plugin", "register_variant"),
    "testing": ("check_model",),
    "auto": (
        "AutoConfig",
        "AutoModel",
        "AutoModelForTabClassification",
        "AutoModelForTabRegression",
        "register_family",
        "register_family_variant",
    ),
    "inference.recipe": ("InferenceRecipe",),
    "prepared_query": ("PreparedQuery",),
    "inference.profiles": ("resolve_inference_profile", "register_inference_profile"),
    "compilation": ("CompileConfig",),
    "callbacks": ("inference_callback", "InferenceEvent", "MemberOutput"),
    "diagnostics": ("record_inference",),
    "distributions": ("PredictiveDistribution", "acquisition_scores"),
    "distillation": ("distill",),
    "explain": ("context_influence",),
    "uncertainty": (
        "ConditionalRandomizationResult", "conditional_randomization_test",
        "PairedComparison", "UncertaintyReport", "label_quality",
        "paired_comparison", "uncertainty_report",
    ),
    "ensemble": (
        "CalibratedClassifier", "PriorCorrectionClassifier",
        "OOFClassifierEnsemble", "OOFRegressorEnsemble",
        "OOFResult", "ProbabilityCalibrator", "member_disagreement", "mix_distributions", "oof_predict",
    ),
    "conditional": ("TabConditionalPredictor",),
    "monotone": ("MonotoneClassifier", "MonotoneRegressor"),
    "multioutput": ("MultiOutputClassifier", "MultiOutputRegressor"),
    "weights": ("Checkpoint", "HubWeights"),
    "batch": ("TabBatch", "TabEpisode", "TabDataCollator"),
    "losses": ("TabLoss",),
    "decoding": ("TabOutputDecoder",),
    "trainer": ("Trainer", "TrainResult"),
    "trainer_evaluation": ("EvalPrediction", "PredictionOutput"),
    "trainer_callback": ("TrainerCallback", "TrainerControl", "TrainerState", "EarlyStoppingCallback"),
    "trainer_runtime": ("distributed_training",),
    "pretraining": ("PretrainingRecipe", "train_stages"),
    "training_args": ("TrainingArguments",),
    "trainer_optimizer": ("list_optimizers", "register_optimizer"),
    "optimization": ("MuonAdamW", "get_scheduler"),
    "prior": (
        "AutoPrior", "GaussianPrior", "KumoPrior", "MixturePrior", "OnlinePrior",
        "PriorConfig", "PriorStep", "list_prior_steps", "register_prior_step",
        "TabICLV2Prior", "list_priors", "register_prior",
    ),
    "training": ("FineTuneResult", "training_batches"),
    "tab_tensor": ("TabTensor",),
    "streaming": ("ContextSample",),
    "selection": (
        "QueryContextSelector", "NearestContext", "ContextIndex", "RetrievalContext",
        "FittedQueryContext",
        "ContextSelector", "IndexContext", "RandomContext", "StratifiedContext", "RecentContext",
        "BalancedContext", "QuantileContext", "KMeansContext",
    ),
    "catalog": ("list_models", "model_info", "register_model"),
    "processing": ("TabProcessor",),
    "processing_io": ("AutoProcessor",),
    "processors": ("Processor", "Sequential", "Dispatch", "Choice"),
    "preprocessing.features": ("register_feature_transform", "feature_transforms"),
    "preprocessing": (
        "NumericalViews",
        "register_numerical_transform",
        "numerical_transforms",
        "register_target_transform",
        "target_transforms",
    ),
    "processing_config": (
        "PreprocessingConfig",
        "PostprocessingConfig",
        "ProcessingRecipe",
    ),
    "postprocessing": (
        "member_reducers",
        "output_transforms",
        "register_member_reducer",
        "register_output_transform",
    ),
    "architecture": ("TabArchitectureConfig",),
    "configuration": ("TabConfig", "TabProcessingConfig", "TabEstimatorConfig", "NumericalICLConfig"),
    "context": (
        "CacheBlock",
        "CacheInfo",
        "CacheTensorInfo",
        "ManagedCache",
        "MemberBatchContext",
        "PreparedContext",
    ),
    "estimator": ("TabEstimator", "NativeTabEstimator"),
    "batching": ("BatchMemory", "BatchPlan", "MemberBatchBudget", "ServingBatchSizing"),
    "inference": ("InferencePreset", "inference_preset", "load_inference_head"),
    "member_cache": ("MemberBatchCache", "record_member_transfers"),
    "modeling_outputs": ("OutputMetadata", "TabModelOutput"),
    "modeling_utils": ("TabModel",),
    "models._numerical_support": ("NumericalICLModel", "CachedNumericalICLModel"),
    "models.registry": ("AttentionSite",),
    "nn.attention": (
        "attention_backend_info",
        "attention_backends",
        "register_attention_backend",
    ),
    "nn.kv_cache": (
        "FP8PerHeadTensor",
        "QuantizedProjection",
        "kv_cache_formats",
        "register_kv_cache_format",
    ),
    "nn.rmsnorm": ("register_rmsnorm_backend", "rmsnorm_backends"),
    "task": ("TabSchema", "TabTask", "ClassificationPrediction", "RegressionPrediction"),
}
_targets = {name: f".{module}" for module, names in _MODULES.items() for name in names}
_targets.update({name: f".models.{module}" for name, module in _MODEL_EXPORTS.items()})
__all__, __getattr__, __dir__ = lazy_exports(globals(), _targets)
__all__.append("__version__")
