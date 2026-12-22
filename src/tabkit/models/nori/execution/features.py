# Adapted from Nori (Apache-2.0). See ../NOTICE.
"""Nori feature pipelines shared by grouped, streamed and cached inference."""

from __future__ import annotations

import random
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder
from sklearn.utils.validation import check_array, check_X_y

from .preprocess import (
    CategoricalFeatureEncoder,
    FeatureShuffler,
    FilterValidFeatures,
    FingerprintFeatureEncoder,
    HighDimFeatureSelector,
    MADWinsorizer,
    MaxFeatureSubsampler,
    PolynomialInteractionGenerator,
    RebalanceFeatureDistribution,
)

NA_PLACEHOLDER = "__MISSING__"


class QueryDependentFeatures(Exception):
    """A selector needs query rows and cannot produce a reusable support cache."""


class NoriFeatures:
    """Fit column encoders on support rows and replay each member's transforms in order."""

    def __init__(self, inference_config, seed, mask_prediction):
        if not inference_config:
            raise ValueError("Nori needs at least one preprocessing pipeline")
        self.inference_config = inference_config
        self.n_estimators = len(inference_config)
        self.seed = seed
        self.mask_prediction = mask_prediction
        self.min_seq_len_for_category_infer = 100
        self.max_unique_num_for_category_infer = 30
        self.min_unique_num_for_numerical_infer = 4
        self.preprocess_num = 10
        self.build_preprocess_pipeline()

    def transform_member(self, member, support, query, categorical, labels, *, require_independent=False):
        train, test, cats = support.copy(), query.copy(), categorical.copy()
        pipe = self.pipelines[member]
        for j, step in enumerate(pipe):
            if require_independent and isinstance(step, HighDimFeatureSelector) and step.fit_on_test and (
                train.shape[1] > step.n_features_threshold or step.binary_threshold <= 1
            ):
                raise QueryDependentFeatures()
            seed = self.seeds[member * self.preprocess_num + self._seed_step_index(pipe, j)]
            train, test, cats = self._fit_transform_step_inductive(step, train, test, cats, seed, y_train=labels)
        return train, test

    def build_preprocess_pipeline(self):
        self.pipelines = []

        rng = random.Random(self.seed)
        rand_gen = np.random.default_rng(self.seed)
        self.seeds = [rng.randint(0, 10000) for _ in range(self.n_estimators * self.preprocess_num)]
        start_idx = rand_gen.integers(0, 1000)
        all_shifts = list(range(start_idx, start_idx + self.n_estimators))
        self.all_shifts = rand_gen.choice(all_shifts, size=self.n_estimators, replace=False)

        if self.mask_prediction:
            for inference_config_item in self.inference_config:
                if "RebalanceFeatureDistribution" not in inference_config_item:
                    continue
                if len(inference_config_item["RebalanceFeatureDistribution"]["worker_tags"]) > 0:
                    for i, v in enumerate(inference_config_item["RebalanceFeatureDistribution"]["worker_tags"]):
                        if v == "power":
                            print(
                                "WARNING: Missing value imputation does not currently support the preprocessing method of power! Using the default worker_tags method"
                            )
                            inference_config_item["RebalanceFeatureDistribution"]["worker_tags"].pop(i)
                            inference_config_item["RebalanceFeatureDistribution"]["worker_tags"].append(None)
                inference_config_item["RebalanceFeatureDistribution"]["discrete_flag"] = True

        for idx in range(self.n_estimators):
            pipeline = []
            inference_config_item = self.inference_config[idx]
            # HighDimFeatureSelector runs BEFORE MaxFeatureSubsampler so we
            # can do supervised top-k selection (corr / MI / ExtraTrees) or
            # SVD projection on binary fingerprints before any random pruning.
            # Self-gates: passthrough on low-dim datasets, identical to today's
            # behavior. Activates only when n_features > threshold OR
            # binary_frac >= threshold.
            if "HighDimFeatureSelector" in inference_config_item:
                pipeline.append(HighDimFeatureSelector(**inference_config_item["HighDimFeatureSelector"]))
            # MaxFeatureSubsampler runs BEFORE poly generator so poly pairs are
            # drawn from the subsampled feature set (matches TabPFN semantics:
            # each estimator sees ≤ max_features original columns).
            if "MaxFeatureSubsampler" in inference_config_item:
                pipeline.append(MaxFeatureSubsampler(**inference_config_item["MaxFeatureSubsampler"]))
            if "PolynomialInteractionGenerator" in inference_config_item:
                pipeline.append(
                    PolynomialInteractionGenerator(**inference_config_item["PolynomialInteractionGenerator"])
                )

            pipeline.append(FilterValidFeatures())

            # MAD winsorization: clip per-column at ±N MAD from median, matching
            # the training-side safety winsorization. Runs BEFORE rebalance so
            # subsequent transforms see clipped values.
            if "MADWinsorizer" in inference_config_item:
                pipeline.append(MADWinsorizer(**inference_config_item["MADWinsorizer"]))

            if "RebalanceFeatureDistribution" in inference_config_item:
                pipeline.append(RebalanceFeatureDistribution(**inference_config_item["RebalanceFeatureDistribution"]))
            if "CategoricalFeatureEncoder" in inference_config_item:
                pipeline.append(CategoricalFeatureEncoder(**inference_config_item["CategoricalFeatureEncoder"]))
            if inference_config_item.get("FingerprintFeatureEncoder", False):
                pipeline.append(FingerprintFeatureEncoder())
            if "FeatureShuffler" in inference_config_item:
                shuffler = FeatureShuffler(**inference_config_item["FeatureShuffler"])
                shuffler.offset = self.all_shifts[idx]
                pipeline.append(shuffler)

            self.pipelines.append(pipeline)

    def _check_n_features(self, X, reset):
        """Check whether the number of features matches the previous evaluation"""
        n_features = X.shape[1]
        if reset:
            self.n_features_in_ = n_features
        else:
            if self.n_features_in_ != n_features:
                raise ValueError(
                    f"X has {n_features} features, but this estimator is expecting {self.n_features_in_} features."
                )

    def validate_data(self, x=None, y=None, reset=True, validate_separately=False, **check_params):
        """
        {'accept_sparse': False, 'dtype': None, 'ensure_all_finite': 'allow-nan'}
        """
        # Validate both x and y simultaneously
        if y is not None:
            x, y = check_X_y(x, y, **check_params)
            self._check_n_features(x, reset=reset)
            return x, y

        # Validate X
        if x is not None:
            x = check_array(x, **check_params)
            self._check_n_features(x, reset=reset)
            return x

        return None

    def convert_x_dtypes(self, x: np.ndarray, dtypes: Literal["float32", "float64"] = "float64"):
        NUMERIC_DTYPE_KINDS = "?bBiufm"
        OBJECT_DTYPE_KINDS = "OV"

        if x.dtype.kind in NUMERIC_DTYPE_KINDS:
            x = pd.DataFrame(x, copy=False, dtype=dtypes)
        elif x.dtype.kind in OBJECT_DTYPE_KINDS:
            x = pd.DataFrame(x, copy=True)
            x = x.convert_dtypes()
        else:
            raise ValueError(f"Unsupport string dtypes! {x.dtype}")

        integer_columns = x.select_dtypes(include=["number"]).columns
        if len(integer_columns) > 0:
            x[integer_columns] = x[integer_columns].astype(dtypes)
        return x

    def _drop_high_cardinality_string_columns(
        self,
        x_train: pd.DataFrame,
        x_test: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        string_cols_pre = x_train.select_dtypes(include=["string", "object"]).columns
        cols_to_drop = []
        for col in string_cols_pre:
            n_unique = x_train[col].nunique()
            n_samples = len(x_train[col])
            if n_samples > 50 and n_unique / n_samples > 0.90:
                cols_to_drop.append(col)
        if cols_to_drop:
            x_train = x_train.drop(columns=cols_to_drop)
            x_test = x_test.drop(columns=cols_to_drop)
        return x_train, x_test

    def _fit_category_encoder(
        self,
        x_train: pd.DataFrame,
        dtype: np.floating = np.float64,
        placeholder: str = NA_PLACEHOLDER,
    ) -> dict:
        ordinal_encoder = OrdinalEncoder(
            categories="auto",
            dtype=dtype,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=np.nan,
        )
        encoded_cols = list(x_train.select_dtypes(include=["category", "string", "bool"]).columns)
        string_cols = list(x_train.select_dtypes(include=["string", "object"]).columns)
        x_train_fit = x_train.copy()
        if string_cols:
            x_train_fit[string_cols] = x_train_fit[string_cols].fillna(placeholder)
        col_encoder = ColumnTransformer(
            transformers=[
                ("encoder", ordinal_encoder, make_column_selector(dtype_include=["category", "string", "bool"]))
            ],
            remainder=FunctionTransformer(),
            sparse_threshold=0.0,
            verbose_feature_names_out=False,
        )
        col_encoder.fit(x_train_fit)
        return {
            "encoder": col_encoder,
            "encoded_cols": encoded_cols,
            "string_cols": string_cols,
            "placeholder": placeholder,
        }

    def _transform_category2num(
        self,
        x: pd.DataFrame,
        encoder_state: dict,
    ) -> np.ndarray:
        x_enc = x.copy()
        string_cols = encoder_state["string_cols"]
        placeholder = encoder_state["placeholder"]
        if string_cols:
            x_enc[string_cols] = x_enc[string_cols].fillna(placeholder)

        X_encoded = encoder_state["encoder"].transform(x_enc)
        if string_cols:
            encoded_cols = encoder_state["encoded_cols"]
            string_output_positions = [encoded_cols.index(col) for col in string_cols]
            placeholder_mask = (x_enc[string_cols] == placeholder).to_numpy()
            X_encoded[:, string_output_positions] = np.where(
                placeholder_mask,
                np.nan,
                X_encoded[:, string_output_positions],
            )
        return X_encoded

    def prepare(
        self,
        x_train: np.ndarray,
        x_test: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        x_train_df = self.convert_x_dtypes(x_train)
        x_test_df = self.convert_x_dtypes(x_test)
        x_train_df, x_test_df = self._drop_high_cardinality_string_columns(
            x_train_df,
            x_test_df,
        )
        encoder_state = self._fit_category_encoder(x_train_df)
        x_train_enc = self._transform_category2num(x_train_df, encoder_state).astype(np.float32)
        x_test_enc = self._transform_category2num(x_test_df, encoder_state).astype(np.float32)
        categorical_idx = self.get_categorical_features_indices(x_train_enc)
        return x_train_enc, x_test_enc, categorical_idx

    def _seed_step_index(self, pipe: list, id_step: int) -> int:
        """Seed-array index for pipeline step `id_step`.

        HighDimFeatureSelector gets the spare last slot (preprocess_num is a
        fixed 10, larger than any real pipeline). Every other step is indexed
        by its position EXCLUDING the HDF step — so adding HDF to a config
        does not shift any downstream step's seed. A config with HDF is then
        byte-identical to one without it on datasets where HDF passes through
        (gate inactive: n_features below threshold).
        """
        if isinstance(pipe[id_step], HighDimFeatureSelector):
            return self.preprocess_num - 1
        return sum(1 for s in pipe[:id_step] if not isinstance(s, HighDimFeatureSelector))

    def _fit_transform_step_inductive(
        self,
        step,
        x_train: np.ndarray,
        x_test: np.ndarray,
        categorical_idx: list[int],
        seed: int,
        y_train: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        # `y_train` is forwarded to selectors that require it (e.g.
        # HighDimFeatureSelector with corr / mi / extratrees). Steps that don't
        # accept a y= kwarg simply ignore it via **kwargs.
        if (
            isinstance(step, HighDimFeatureSelector)
            and getattr(step, "fit_on_test", False)
            and x_test is not None
            and len(x_test)
        ):
            # Experimental transductive fit: the projection sees the test rows' feature distribution (no labels).
            categorical_idx = step.fit(np.vstack([x_train, x_test]), categorical_idx, seed, y=None)
        else:
            categorical_idx = step.fit(x_train, categorical_idx, seed, y=y_train)
        if isinstance(step, FingerprintFeatureEncoder):
            x_train_out, categorical_idx = step.transform(x_train, is_test=False)
            x_test_out, categorical_idx = step.transform(x_test, is_test=True)
            return x_train_out, x_test_out, categorical_idx

        if isinstance(step, FilterValidFeatures):
            x_train_out, categorical_idx = step.transform(x_train)
            train_invalid = None if step.invalid_features is None else step.invalid_features.copy()
            x_test_out, categorical_idx = step.transform(x_test)
            test_invalid = None if step.invalid_features is None else step.invalid_features.copy()
            if train_invalid is None:
                step.invalid_features = test_invalid
            elif test_invalid is None:
                step.invalid_features = train_invalid
            else:
                step.invalid_features = np.concatenate([train_invalid, test_invalid], axis=0)
            return x_train_out, x_test_out, categorical_idx

        x_train_out, categorical_idx = step.transform(x_train)
        x_test_out, categorical_idx = step.transform(x_test)
        return x_train_out, x_test_out, categorical_idx

    def get_categorical_features_indices(self, x: np.ndarray):
        if x.shape[0] < self.min_seq_len_for_category_infer:
            return []
        categorical_idx = []
        for idx, col in enumerate(x.T):
            if len(np.unique(col)) < self.min_unique_num_for_numerical_infer:
                categorical_idx.append(idx)
        return categorical_idx
