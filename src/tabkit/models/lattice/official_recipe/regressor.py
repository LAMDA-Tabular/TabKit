# Adapted from TabICL v2 (https://github.com/soda-inria/tabicl).
# Copyright (c) 2025 Soda team @ Inria. BSD 3-Clause License.
# See ../NOTICE and ../layers/LICENSE.

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Optional, List, Dict

import numpy as np
import torch

from sklearn.base import RegressorMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .base import LatticeBaseEstimator
from ....inference.threads import estimator_threads
from ....postprocessing import mean_inverse_transformed_members
from ....preprocessing.validation import validate_data, _num_samples

from ..layers.inference_config import InferenceConfig
from ..layers.kv_cache import LatticeCache


class LatticeRegressor(RegressorMixin, LatticeBaseEstimator):
    """Tabular In-Context Learning (LatticeModel) Regressor with scikit-learn interface.

    This regressor applies LatticeModel to tabular data regression, using an ensemble
    of transformed dataset views to improve predictions. The ensemble members are
    created by applying different normalization methods and feature permutations.

    Parameters
    ----------
    n_estimators : int, default=8
        Number of estimators for ensemble predictions.

    ensemble_mode : {"global", "legacy"}, default="global"
        Generate permutation pairs globally before assigning preprocessing
        branches. "legacy" restores the previous cross-branch reuse policy.

    categorical_indices : list[int] or None, default=None
        Categorical column positions in the original input. If None, DataFrame
        dtypes determine categories; numerical arrays are treated as numerical.
        Indices are remapped through encoding, filtering and view permutations.

    norm_methods : str or list[str] or None, default=None
        Normalization methods to apply:
        - 'none': Standardization and outlier handling only
        - 'power': Yeo-Johnson power transform
        - 'quantile': Transform features to an approximately normal distribution.
        - 'quantile_rtdl': Quantile transform that adds noise to training data before fitting.
        - 'robust': Scale using median and quantiles
        - 'asinh': Median/IQR scaling followed by inverse hyperbolic sine
        - '<method>_svd': Append support-fitted SVD columns to that method
        Can be a single string or a list of methods to use across ensemble members.
        With preprocessing="auto", None selects the Lattice recipe. Explicit methods
        select the legacy recipe (whose None default is ["none", "power"]). An asinh or SVD
        branch enables type-aware preprocessing for all branches (numeric
        transforms exclude categorical columns); otherwise the original
        encoded-column preprocessing and feature_mask support are retained.

    feat_shuffle_method : str, default='latin'
        Feature permutation strategy:
        - 'none': No shuffling and preserve original feature order
        - 'shift': Circular shifting of feature columns
        - 'random': Random permutation of features
        - 'latin': Latin square patterns for systematic feature permutations

    outlier_threshold : float, default=4.0
        Z-score threshold for outlier detection and clipping. Values with
        :math:`|z| > \text{threshold}` are considered outliers.

    batch_size : int, "auto" or None, default=8
        "auto" adapts member batches to device memory and stages KV from pinned
        CPU memory with asynchronous prefetch on CUDA.
        Batch size for inference. If None, all ensemble members are processed in a single batch.
        Adjust this parameter based on available memory. Lower values use less memory but may
        be slower.

    kv_cache : bool or str, default=False
        Controls caching of training data computations to speed up subsequent
        ``predict`` calls. The cache is built during ``fit()``.

        - False: No caching.
        - True or "kv": Cache key-value projections from both column embedding
          and ICL transformer layers. Fast inference but memory-heavy for large
          training sets.
        - "repr": Cache column embedding KV projections and row interaction outputs
          (representations). Uses ~24x less memory than "kv" for the ICL part,
          at the cost of re-running the ICL transformer at predict time.

        The cache retains whatever dtype the model produced during ``fit()``
        (float16 when AMP is active, float32 otherwise). If the cache is later
        loaded or stored on CPU, its dtype is preserved. Actual CPU prediction
        or CUDA prediction without AMP upcasts it to float32 before execution.

    kv_cache_device : {"auto", "cpu"}, default="auto"
        With ``batch_size="auto"`` on CUDA, ``"auto"`` keeps KV on the GPU when
        it fits the residency budget (a quarter of the reclaimable memory) and
        otherwise in pinned CPU memory, staged per member batch. ``"cpu"``
        always stages from host memory, which is slower on small tables.
        Loading defers promotion to predict.

    model_path : str | Path, optional
        Path to a local checkpoint file. If omitted, ``reg.ckpt`` is downloaded
        from the Hugging Face Hub (``hachure-ai/Lattice``) on first use and
        cached locally. Pass a local path for offline use.

    model_size : {"default", "tiny"}, default="default"
        Released checkpoint repository to download when ``model_path`` is None.
        ``"default"`` uses ``hachure-ai/Lattice``; ``"tiny"`` uses the smaller
        ``hachure-ai/Lattice-tiny``. Ignored when ``model_path`` is given.

    device : Optional[str or torch.device], default=None
        Device to use for inference. If None, automatically selects CUDA if
        available, otherwise CPU. Can be specified as a string (``'cuda'``,
        ``'cpu'``, ``'mps'``) or a ``torch.device`` object. MPS (Apple Silicon
        GPU) is supported but must be explicitly requested.

    use_amp : bool or "auto", default="auto"
        Controls automatic mixed precision (AMP) for inference.
        - True / False: force on / off.
        - "auto": Automatically enable AMP based on input data size using the following heuristic:

            +--------------------------------------+-------+-------+
            | Regime                               |  AMP  |  FA3  |
            +======================================+=======+=======+
            | Small  (n < 1024 & feat < 60)        |  off  |  off  |
            +--------------------------------------+-------+-------+
            | Medium (above small, n < 10240)      |  on   |  off  |
            +--------------------------------------+-------+-------+
            | Large  (n >= 10240)                  |  on   |  on   |
            +--------------------------------------+-------+-------+

            The above heuristic is based on the observation that AMP can introduce overhead that outweighs
            its benefits for small inputs. In addition, it assumes that the training set is large relative to
            the test set and does not account for KV-cache scenarios. If it is suboptimal for your workload,
            set it explicitly.

    use_fa3 : bool or "auto", default="auto"
        Whether to use Flash Attention 3 that can speed up inference for large datasets on NVIDIA Hopper
        GPUs like H100. Only effective when FA3 is installed.
        - True / False: force on / off.
        - "auto": Automatically enable FA3 based on input data size using a simple heuristic (see above).

    memory_budget_mb : float, optional
        Temporary workspace per encoder stage. The default uses the shared operation budget.

    offload_mode : str, optional
        Keep column outputs on the execution device by default. Use "cpu" or "disk"
        for explicit offload. This is independent of the fitted context cache.

    disk_offload_dir : str, optional
        Directory for memory-mapped column outputs when offload_mode="disk".

    random_state : int or None, default=42
        Random seed for reproducibility of ensemble generation, affecting feature
        shuffling and other randomized operations.

    n_jobs : int or None, default=None
        PyTorch CPU threads during prediction. None keeps the current setting.
        Positive values are capped by the enclosing CPU allocation. Use -1 for
        the full allocation or -2 to leave one CPU free.

    verbose : bool, default=False
        Whether to print detailed information during inference.

    inference_config : InferenceConfig or dict, optional
        Override stage settings with a dictionary keyed by "COL_CONFIG", "ROW_CONFIG"
        or "ICL_CONFIG". A complete InferenceConfig replaces all stage defaults.

    preprocessing : {"auto", "lattice", "legacy"}, default="auto"
        Lattice-style support-fitted feature processing on the model's device.
        "auto" selects Lattice when norm_methods is None and ensemble_mode is
        "global"; explicit norm_methods retain legacy preprocessing. "legacy"
        with norm_methods=None restores the previous none/power default.
        Each four-member cycle uses one none, one power, and two rank views.
        Lattice also uses category counts, numerical sign flips, and at most 1000
        features per view.

    Attributes
    ----------
    n_features_in_ : int
        Number of features in the training data.

    n_samples_in_ : int
        Number of samples in the training data.

    feature_names_in_ : ndarray of shape ``(n_features_in_,)`` or None
        Feature names seen during ``fit``. Only set when the input ``X`` has
        feature names (e.g., a pandas DataFrame with string column names).

    X_encoder_ : TransformToNumerical
        Encoder for transforming input features to numerical values.

    y_scaler_ : StandardScaler
        Scaler for transforming target values.

    ensemble_generator_ : EnsembleGenerator
        Fitted ensemble generator that creates multiple dataset views.

    model_ : LatticeModel
        The loaded LatticeModel model used for predictions.

    model_path_ : str
        Path to the loaded checkpoint file.

    model_config_ : dict
        Configuration dictionary from the loaded checkpoint.

    device_ : torch.device
        The device where the model is loaded and computations are performed.

    inference_config_ : InferenceConfig
        The inference configuration.

    cache_mode_ : str or None
        The resolved caching mode, set during ``fit()`` based on the ``kv_cache``
        init parameter. One of ``"kv"``, ``"repr"``, or ``None`` (no caching).

    model_kv_cache_ : dict[str, LatticeCache] or None
        Pre-computed KV caches for training data, keyed by normalization method.
        Created during ``fit()`` when ``kv_cache`` is enabled. When set,
        ``predict()`` reuses the cached key-value projections instead of
        re-processing training data, enabling faster inference on multiple test sets.
    """

    _default_checkpoint_file = "reg.ckpt"

    def __init__(
        self,
        n_estimators: int = 8,
        norm_methods: Optional[str | List[str]] = None,
        feat_shuffle_method: str = "latin",
        outlier_threshold: float = 3.0,
        batch_size: int | str | None = 8,
        kv_cache: bool | str = False,
        model_path: Optional[str | Path] = None,
        model_size: str = "default",
        device: Optional[str | torch.device] = None,
        use_amp: bool | str = "auto",
        use_fa3: bool | str = "auto",
        offload_mode: str | None = None,
        memory_budget_mb: float | None = None,
        disk_offload_dir: Optional[str] = None,
        random_state: int | None = 42,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        inference_config: Optional[InferenceConfig | Dict] = None,
        ensemble_mode: str = "global",
        categorical_indices: Optional[List[int]] = None,
        preprocessing: str = "auto",
        kv_cache_device: str = "auto",
    ):
        self.n_estimators = n_estimators
        self.norm_methods = norm_methods
        self.feat_shuffle_method = feat_shuffle_method
        self.outlier_threshold = outlier_threshold
        self.batch_size = batch_size
        # LATTICE_KV_CACHE=1 enables the KV cache for harnesses that
        # cannot pass the constructor argument through their estimator cloning.
        self.kv_cache = kv_cache or os.environ.get("LATTICE_KV_CACHE", "0") == "1"
        self.model_path = model_path
        self.model_size = model_size
        self.device = device
        self.use_amp = use_amp
        self.use_fa3 = use_fa3
        self.offload_mode = offload_mode
        self.memory_budget_mb = memory_budget_mb
        self.disk_offload_dir = disk_offload_dir
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self.inference_config = inference_config
        self.ensemble_mode = ensemble_mode
        self.categorical_indices = categorical_indices
        self.preprocessing = preprocessing
        self.kv_cache_device = kv_cache_device

    def fit(self, X: np.ndarray, y: np.ndarray) -> LatticeRegressor:
        """Fit the regressor to training data.

        Prepares the model for prediction by:

        1. Scaling target values using StandardScaler
        2. Converting input features to numerical values
        3. Fitting the ensemble generator to create transformed dataset views
        4. Loading the pre-trained LatticeModel model
        5. Optionally pre-computing KV caches for training data to speed up inference
           (controlled by the ``kv_cache`` init parameter)

        The model itself is not trained on the data; it uses in-context learning
        at inference time. This method only prepares the data transformations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training input data.

        y : array-like of shape (n_samples,)
            Training target values.

        Returns
        -------
        self : LatticeRegressor
            Fitted regressor instance.
        """

        if y is None:
            raise ValueError("This regressor requires y to be passed, but the target y is None.")

        X, y = validate_data(self, X, y, dtype=None, skip_check_array=True)
        self.batching_info_ = []

        # Ensure y is numeric
        y = np.asarray(y, dtype=np.float32)

        # Warn and flatten 2D column-vector y
        if y.ndim == 2 and y.shape[1] == 1:
            from sklearn.exceptions import DataConversionWarning

            warnings.warn(
                "A column-vector y was passed when a 1d array was expected. Please change "
                "the shape of y to (n_samples, ), for example using ravel().",
                DataConversionWarning,
                stacklevel=2,
            )
            y = y.ravel()

        # Device setup
        self._resolve_device()

        # Inference configuration
        self.n_samples_in_ = _num_samples(X)
        self._build_inference_config()

        # Load the pre-trained LatticeModel model
        self._load_model()
        self.model_.to(self.device_)
        self._maybe_install_fastpath(self.n_samples_in_)

        # Scale target values
        self.y_scaler_ = StandardScaler()
        y_scaled = self.y_scaler_.fit_transform(y.reshape(-1, 1)).flatten()

        self._fit_ensemble(X, y_scaled, classification=False)

        self._fit_context_cache()
        return self

    def _batch_forward(
        self,
        Xs: np.ndarray,
        ys: np.ndarray,
        output_type: str | list[str] = "mean",
        alphas: Optional[List[float]] = None,
        cat_masks: Optional[np.ndarray] = None,
    ) -> np.ndarray | dict[str, np.ndarray]:
        """Process model forward passes in batches to manage memory efficiently.

        This method handles the batched inference through the LatticeModel model,
        dividing the ensemble members into smaller batches to avoid out-of-memory errors.

        Parameters
        ----------
        Xs : np.ndarray
            Input features of shape ``(n_datasets, n_samples, n_features)``, where
            ``n_datasets`` is the number of ensemble members.

        ys : np.ndarray
            Training labels of shape ``(n_datasets, train_size)``, where ``train_size``
            is the number of samples used for in-context learning.

        output_type : str or list of str, default="mean"
            Type of output to return (``"mean"``, ``"median"``, ``"variance"``,
            or ``"quantiles"``).

        alphas : list of float or None, default=None
            Probability levels to return if ``output_type`` includes ``"quantiles"``.

        Returns
        -------
        np.ndarray or dict[str, np.ndarray]
            Model outputs. Shape depends on ``output_type``.
        """

        if self.batch_size == "auto":
            from .adaptive_batching import predict

            quantiles = predict(self, Xs, y=ys, masks=cat_masks)
            return self._quantile_outputs(quantiles, output_type, alphas)

        batch_size = self._resolve_batch_size(Xs.shape[0], Xs.shape[1])
        n_batches = int(np.ceil(Xs.shape[0] / batch_size))
        Xs = np.array_split(Xs, n_batches)
        ys = np.array_split(ys, n_batches)

        output_type = [output_type] if isinstance(output_type, str) else output_type
        results = {key: [] for key in output_type}

        offset = 0
        for X_batch, y_batch in zip(Xs, ys):
            end = offset + X_batch.shape[0]
            cat_kwargs = self._cat_kwargs(cat_masks, offset, end)
            offset = end
            X_batch = torch.from_numpy(X_batch).float().to(self.device_)
            y_batch = torch.from_numpy(y_batch).float().to(self.device_)

            with torch.no_grad(), self._amp_context():
                out = self.model_.predict_stats(
                    X_batch,
                    y_batch,
                    output_type=output_type,
                    alphas=alphas,
                    inference_config=self.inference_config_,
                    **cat_kwargs,
                )
                if isinstance(out, dict):
                    for key in output_type:
                        results[key].append(out[key].float().cpu().numpy())
                else:
                    results[output_type[0]].append(out.float().cpu().numpy())

        # Concatenate batches
        for key in results:
            results[key] = np.concatenate(results[key], axis=0)

        if len(output_type) == 1:
            return results[output_type[0]]

        return results

    def _batch_forward_with_cache(
        self,
        Xs: np.ndarray,
        kv_cache: LatticeCache,
        output_type: str | list[str] = "mean",
        alphas: Optional[List[float]] = None,
        cat_masks: Optional[np.ndarray] = None,
    ) -> np.ndarray | dict[str, np.ndarray]:
        """Process model forward passes using a pre-computed KV cache.

        The cache is sliced along the batch dimension to match each batch.

        Parameters
        ----------
        Xs : np.ndarray
            Test features of shape ``(n_datasets, test_size, n_features)``.

        kv_cache : LatticeCache
            Single KV cache for all estimators of a normalization method.

        output_type : str or list of str, default="mean"
            Type of output to return (``"mean"``, ``"median"``, ``"variance"``,
            or ``"quantiles"``).

        alphas : list of float or None, default=None
            Probability levels to return if ``output_type`` includes ``"quantiles"``.

        Returns
        -------
        np.ndarray or dict[str, np.ndarray]
            Model outputs. Shape depends on ``output_type``.
        """
        if self._uses_adaptive_cache():
            from .adaptive_batching import predict

            quantiles = predict(self, Xs, masks=cat_masks, cache=kv_cache)
            return self._quantile_outputs(quantiles, output_type, alphas)

        n_total = Xs.shape[0]
        batch_size = self._resolve_batch_size(n_total, Xs.shape[1])
        n_batches = int(np.ceil(n_total / batch_size))
        Xs_split = np.array_split(Xs, n_batches)

        output_type = [output_type] if isinstance(output_type, str) else output_type
        results = {key: [] for key in output_type}

        offset = 0
        for X_batch in Xs_split:
            bs = X_batch.shape[0]
            cache_subset = kv_cache.slice_batch(offset, offset + bs)
            cat_kwargs = self._cat_kwargs(cat_masks, offset, offset + bs)
            offset += bs

            # Query rows are independent once the support side lives in the
            # cache, so chunking them is exact up to matmul reduction order and
            # bounds the peak activation.
            rows_per_chunk = self._test_rows_per_forward(X_batch.shape[1], X_batch.shape[2])
            rows_per_chunk = max(1, min(rows_per_chunk, self._max_batched_rows // bs))
            member_results = {key: [] for key in output_type}
            for start in range(0, X_batch.shape[1], rows_per_chunk):
                X_chunk = torch.from_numpy(
                    X_batch[:, start : start + rows_per_chunk]
                ).float().to(self.device_)
                with torch.no_grad(), self._amp_context():
                    out = self.model_.predict_stats_with_cache(
                        X_test=X_chunk,
                        output_type=output_type,
                        alphas=alphas,
                        cache=cache_subset,
                        use_cache=True,
                        store_cache=False,
                        inference_config=self.inference_config_,
                        **cat_kwargs,
                    )
                    if isinstance(out, dict):
                        for key in output_type:
                            member_results[key].append(out[key].float().cpu().numpy())
                    else:
                        member_results[output_type[0]].append(out.float().cpu().numpy())

            for key in output_type:
                results[key].append(np.concatenate(member_results[key], axis=1))

        # Concatenate batches
        for key in results:
            results[key] = np.concatenate(results[key], axis=0)

        if len(output_type) == 1:
            return results[output_type[0]]

        return results

    @estimator_threads("n_jobs")
    def predict(
        self,
        X: np.ndarray,
        output_type: str | list[str] = "mean",
        alphas: Optional[List[float]] = None,
        *,
        mask_nan_features: bool = False,
    ) -> np.ndarray | dict[str, np.ndarray]:
        """Predict target values for test samples.

        Applies the ensemble of LatticeModel models to make predictions, with each ensemble
        member providing predictions that are then averaged. The method:

        1. Transforms input data using the fitted encoders
        2. Applies the ensemble generator to create multiple views
        3. Forwards each view through the model
        4. Averages predictions across ensemble members
        5. Inverse transforms predictions to original scale

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples for prediction. Missing values, including entirely
            missing query columns, use the fitted encoder's missing-value handling.

        mask_nan_features : bool, default=False
            Explicitly interpret all-NaN query columns as absent features for
            SHAP explanations. Only supported by the legacy ensemble generator
            (without asinh or SVD branches). Leave False for ordinary prediction.

        output_type : str or list of str, default="mean"
            Determines the type of output to return.

            - If ``"mean"``, returns the mean over the predicted distribution.
            - If ``"median"``, returns the median over the predicted distribution.
            - If ``"quantiles"``, returns the quantiles of the predicted distribution.
              The parameter ``alphas`` determines which quantiles are returned.
            - If ``"raw_quantiles"``, returns the raw quantiles (direct outputs of LatticeModel).
            - If a list of str, returns multiple types of outputs as specified in the list.

        alphas : list of float or None, default=None
            The probability levels to return if ``output_type="quantiles"``.

            By default, the ``[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]``
            quantiles are returned. The predictions per quantile match
            the input order.

        Returns
        -------
        np.ndarray of shape (n_samples,) or dict[str, np.ndarray]
            An array of shape ``(n_samples,)`` if ``output_type`` is ``"mean"`` or
            ``"median"``, or an array of shape ``(n_samples, n_quantiles)`` if
            ``output_type`` is ``"quantiles"`` or ``"raw_quantiles"``.

            If ``output_type`` is a list of str, returns a dictionary with keys as
            specified in the list and values as the corresponding predictions.
        """
        check_is_fitted(self)
        self._move_cache_to_device(for_inference=True)
        if isinstance(X, np.ndarray) and len(X.shape) == 1:
            # Reject 1D arrays to maintain sklearn compatibility
            raise ValueError("The provided input X is one-dimensional. Reshape your data.")

        # Check if prediction is possible
        has_kv_cache = hasattr(self, "model_kv_cache_") and self.model_kv_cache_ is not None
        has_training_data = (
            hasattr(self, "ensemble_generator_") and getattr(self.ensemble_generator_, "X_", None) is not None
        )
        if not has_kv_cache and not has_training_data:
            raise RuntimeError(
                "Cannot predict: this estimator was saved without training data and has no KV cache. "
                "Predictions require either cached KV projections or the original training data. "
                "Re-fit the estimator or load from a file saved with save_training_data=True or "
                "save_kv_cache=True."
            )

        # Preserve DataFrame structure to retain column names and types for correct feature transformation
        X = validate_data(self, X, reset=False, dtype=None, skip_check_array=True)

        # Natural missingness must not change the feature set with query batching.
        # SHAP's all-NaN convention is opt-in, never inferred in normal prediction.
        feature_mask = None
        if mask_nan_features:
            if hasattr(X, "columns"):  # check for dataframe without importing pandas
                feature_mask = X.isna().all(axis=0).to_numpy()
            else:
                arr = np.asarray(X)
                if np.issubdtype(arr.dtype, np.number):
                    feature_mask = np.isnan(arr).all(axis=0)
                else:
                    # object dtype: v != v is True only for NaN in IEEE 754, safe for strings too
                    feature_mask = np.array([all(v != v for v in arr[:, i]) for i in range(arr.shape[1])])
        if feature_mask is not None and not np.any(feature_mask):
            feature_mask = None

        # Fill explicit masks on a copy; never mutate the caller's query data.
        if feature_mask is not None:
            X = X.copy() if hasattr(X, "columns") else np.array(X, copy=True)
            if hasattr(X, "columns"):  # Proxy way to check whether X is a dataframe
                X.iloc[:, feature_mask] = 0.0
            else:
                X[:, feature_mask] = 0.0

        X = self.X_encoder_.transform(X)

        output_type = [output_type] if isinstance(output_type, str) else list(output_type)
        requested_output = output_type
        lattice = self.preprocessing_ == "lattice"
        if lattice:
            from .regression_inference import predict_lattice

            return predict_lattice(self, X, requested_output, alphas, feature_mask)

        # Skip KV cache when features are masked
        has_kv_cache = hasattr(self, "model_kv_cache_") and self.model_kv_cache_ is not None
        use_cache = has_kv_cache and feature_mask is None

        if use_cache:
            # Cache exists: forward only test data and use the pre-computed cache for training data
            test_data = self._ensemble_data(X, mode="test")
            results = {key: [] for key in output_type}
            for norm_method, (Xs_test,) in test_data:
                kv_cache = self.model_kv_cache_[norm_method]
                batch_out = self._batch_forward_with_cache(
                    Xs_test, kv_cache, output_type=output_type, alphas=alphas,
                    cat_masks=self._ensemble_cat_masks(norm_method),
                )
                if isinstance(batch_out, dict):
                    for key in output_type:
                        results[key].append(batch_out[key])
                else:
                    results[output_type[0]].append(batch_out)
        else:
            # No cache or masked features: forward both training and test data
            data = self._ensemble_data(X, mode="both", feature_mask=feature_mask)
            results = {key: [] for key in output_type}
            for norm_method, (Xs, ys) in data:
                batch_out = self._batch_forward(
                    Xs, ys, output_type=output_type, alphas=alphas,
                    cat_masks=self._ensemble_cat_masks(norm_method, feature_mask),
                )
                if isinstance(batch_out, dict):
                    for key in output_type:
                        results[key].append(batch_out[key])
                else:
                    results[output_type[0]].append(batch_out)

        # Concatenate across ensemble members and apply inverse transform
        return mean_inverse_transformed_members(results, self.y_scaler_)

    def _quantile_outputs(self, quantiles, output_type, alphas=None):
        """Read statistics from quantiles without changing member axes."""
        keys = [output_type] if isinstance(output_type, str) else list(output_type)
        values = torch.from_numpy(quantiles)
        results = {}
        if "raw_quantiles" in keys:
            results["raw_quantiles"] = quantiles
        if "mean" in keys:
            results["mean"] = quantiles.mean(axis=-1)
        if "variance" in keys:
            results["variance"] = quantiles.var(axis=-1, ddof=1)
        if "median" in keys or "quantiles" in keys:
            dist = self.model_.quantile_dist(values)
            if "median" in keys:
                results["median"] = dist.icdf(torch.tensor(0.5, dtype=values.dtype)).numpy()
            if "quantiles" in keys:
                levels = alphas if alphas is not None else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
                results["quantiles"] = dist.icdf(torch.tensor(levels, dtype=values.dtype)).numpy()
        return results[keys[0]] if len(keys) == 1 else results

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags
