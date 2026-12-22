"""Released per-task support preparation and ensemble readout."""

from __future__ import annotations

from dataclasses import replace
import logging
import numpy as np
import torch
from sklearn.feature_selection import f_regression

from ....batching import forward_in_chunks
from ....callbacks import observe_members
from ....postprocessing import mean_members
from ..configuration_exaone_tabular import FEATURE_SELECTION
from ..execution import _InferenceExecutor
from .ecoc import ECOCCodec
from .ensemble import (
    EnsemblePlan,
    aggregate_probabilities,
    build_ensemble_inputs,
    fit_member_weights,
    _classify_columns,
    _svd_applies,
)
from .feature_selection import select_features
from .preprocessing import TabPreprocessor

_logger = logging.getLogger(__name__)
_VALIDATION_SPLIT_SEED = 0
_SVD_SPLIT_SEED = 1234567


class _FittedRecipe:
    def __init__(self, head, manifest, max_vram_bytes):
        self.head = head
        self.manifest = manifest
        self.max_vram_bytes = max_vram_bytes
        self._fitted_state = None
        self.member_caches = {}

    @property
    def model(self):
        return self.head.network

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _state(self):
        return self._fitted_state

    def _forward_chunked(self, support, labels, query, *, pass_key=None):
        key = pass_key or (0, self.manifest.runtime.seed)
        executor = _InferenceExecutor(
            self.manifest, device=self.device, max_vram_bytes=self.max_vram_bytes
        )
        if key not in self.member_caches:
            return executor.forward(self.model, support, labels, query)

        from ..processing_exaone_tabular import CachedNetwork

        # Runtime layer slots belong to this request. Only the frozen weights are shared.
        runner = CachedNetwork()
        runner.head, runner.device = self.head, self.device
        members, cache = self.member_caches[key]
        staged = cache.iter_on(self.device)
        outputs = []
        start = 0
        for i in members:
            if start < i:
                outputs.append(executor.forward(
                    self.model, support[start:i], labels[start:i], query[start:i]
                ))
            layers = next(staged)
            part = slice(i, i + 1)
            outputs.append(forward_in_chunks(
                lambda rows: runner.decode_group(support[part], labels[part], query[part, rows], layers),
                rows=query.shape[1], batch_size=self.manifest.runtime.query_batch_limit,
                device=self.device, dim=1,
            ))
            start = i + 1
        if start < len(support):
            outputs.append(executor.forward(
                self.model, support[start:], labels[start:], query[start:]
            ))
        return torch.cat(outputs)


class ClassificationRecipe(_FittedRecipe):
    feature_selection = FEATURE_SELECTION

    @property
    def _selection_target(self):
        return min(
            self.feature_selection.target_feature_count,
            self.manifest.runtime.feature_limit,
        )

    @property
    def classes_(self) -> np.ndarray:
        return self._state()["classes"].copy()

    @property
    def n_classes_(self) -> int:
        return int(self._state()["classes"].size)

    def fit(self, features: np.ndarray, targets: np.ndarray) -> "ClassificationRecipe":
        if not isinstance(features, np.ndarray):
            raise TypeError("features must be a NumPy array")
        if not isinstance(targets, np.ndarray):
            raise TypeError("targets must be a NumPy array")
        if features.ndim != 2:
            raise ValueError("features must have rank two")
        if targets.ndim != 1:
            raise ValueError("targets must have rank one")
        if features.shape[0] == 0:
            raise ValueError("training data must be nonempty")
        if targets.shape[0] != features.shape[0]:
            raise ValueError("features and targets must have equal row counts")
        if self._contains_missing(targets):
            raise ValueError("targets must not contain missing values")

        # All work is local until the final assignment, preserving a previous
        # successful fit if validation or preprocessing fails.
        try:
            classes, ordinal = np.unique(targets, return_inverse=True)
        except (TypeError, ValueError) as exc:
            raise TypeError("target classes must be mutually orderable") from exc
        if classes.size < 2:
            raise ValueError("at least two target classes are required")
        ordinal = np.asarray(ordinal, dtype=np.int64)

        # Selection runs on the raw table, before preprocessing, and hands the
        # preprocessor its columns; narrow tables skip the pre-pass entirely.
        selected_columns = None
        if features.shape[1] > self._selection_target:
            selected_columns = select_features(
                model=self.model,
                features=features,
                targets=ordinal,
                config=replace(
                    self.feature_selection,
                    target_feature_count=self._selection_target,
                ),
                max_vram_bytes=self.max_vram_bytes,
            )
        preprocessor = TabPreprocessor(
            self.manifest.runtime.feature_limit,
            gaussianize=False,
            feature_count_rescale=False,
            fixed_columns=selected_columns,
        )
        prepared = preprocessor.fit_transform(features, ordinal)
        values = np.array(prepared.values, copy=True)

        row_limit = self.manifest.runtime.support_row_limit
        if values.shape[0] > row_limit:
            indices = np.random.default_rng(self.manifest.runtime.seed).choice(
                values.shape[0], size=row_limit, replace=False
            )
            values = np.array(values[indices], copy=True)
            ordinal = np.array(ordinal[indices], dtype=np.int64, copy=True)
        else:
            ordinal = np.array(ordinal, dtype=np.int64, copy=True)

        codec = None
        if classes.size > self.manifest.model.class_capacity:
            codec = ECOCCodec(
                int(classes.size),
                self.manifest.model.class_capacity,
                redundancy=4,
                strategy="rest",
                aggregation="log_likelihood",
                retries=50,
                seed=self.manifest.runtime.seed,
            )
        new_state = {
            "preprocessor": preprocessor,
            "classes": np.array(classes, copy=True),
            "n_features": features.shape[1],
            "selected_columns": selected_columns,
            "support_x": values,
            "support_y": ordinal,
            "codec": codec,
        }
        self._fitted_state = new_state
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        state = self._state()
        if not isinstance(features, np.ndarray):
            raise TypeError("features must be a NumPy array")
        if features.ndim != 2:
            raise ValueError("features must have rank two")
        if features.shape[1] != state["n_features"]:
            raise ValueError("query feature width differs from fitted width")
        if features.shape[0] == 0:
            # Validate the feature domain through the fitted boundary while
            # deliberately avoiding model execution.
            state["preprocessor"].transform(features)
            return np.empty((0, state["classes"].size), dtype=np.float64)

        query = np.array(state["preprocessor"].transform(features).values, copy=True)
        self.model.eval()
        with torch.inference_mode():
            if state["codec"] is None:
                probabilities = self._infer_problem(
                    state["support_x"],
                    state["support_y"],
                    query,
                    int(state["classes"].size),
                )
            else:
                encoded = state["codec"].encode(state["support_y"])
                rows = [
                    self._infer_ecoc_row(state["support_x"], encoded[index], query)
                    for index in range(encoded.shape[0])
                ]
                probabilities = state["codec"].decode(np.stack(rows, axis=0))
        return self._finalize_probabilities(probabilities, features.shape[0])

    def _infer_problem(
        self,
        support_x: np.ndarray,
        support_y: np.ndarray,
        query_x: np.ndarray,
        class_count: int,
    ) -> np.ndarray:
        represented, remapped_targets = np.unique(support_y, return_inverse=True)
        represented = np.asarray(represented, dtype=np.int64)
        contiguous = represented.size == class_count and np.array_equal(
            represented, np.arange(class_count, dtype=np.int64)
        )
        if not contiguous:
            if represented.size == 0:
                raise RuntimeError("support labels are empty")
            if np.any(represented < 0) or np.any(represented >= class_count):
                raise RuntimeError("support labels are outside the class range")
            if represented.size == 1:
                probabilities = np.zeros(
                    (query_x.shape[0], class_count), dtype=np.float64
                )
                probabilities[:, int(represented[0])] = 1.0
                return probabilities

            local = self._infer_problem(
                support_x,
                np.asarray(remapped_targets, dtype=np.int64),
                query_x,
                int(represented.size),
            )
            probabilities = np.zeros((query_x.shape[0], class_count), dtype=np.float64)
            probabilities[:, represented] = np.asarray(local, dtype=np.float64)
            return probabilities

        x_support = torch.as_tensor(support_x, dtype=torch.float32, device=self.device)
        y_support = torch.as_tensor(support_y, dtype=torch.float32, device=self.device)
        x_query = torch.as_tensor(query_x, dtype=torch.float32, device=self.device)
        plan = EnsemblePlan(
            members=self.manifest.runtime.ensemble_count,
            transforms=self.manifest.model.member_transforms,
            seed=self.manifest.runtime.seed,
            n_svd=0,
        )
        ens_xs, ens_ys, ens_xq, fitted_plan = build_ensemble_inputs(
            x_support, y_support, x_query, plan
        )
        logits = self._forward_chunked(ens_xs, ens_ys, ens_xq)
        expected = (
            self.manifest.runtime.ensemble_count,
            query_x.shape[0],
            self.manifest.model.class_capacity,
        )
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != expected:
            raise RuntimeError("model returned logits with an invalid shape")
        selected_logits = logits[..., :class_count]
        result = aggregate_probabilities(
            selected_logits, fitted_plan, policy=self.manifest.model.postprocessing
        )
        if not isinstance(result, torch.Tensor):
            raise RuntimeError("probability aggregation returned an invalid result")
        result = result.detach().to(device="cpu")
        if result.dtype not in (torch.float32, torch.float64):
            result = result.to(dtype=torch.float32)
        return result.numpy()

    def _infer_ecoc_row(
        self,
        support_x: np.ndarray,
        encoded_targets: np.ndarray,
        query_x: np.ndarray,
    ) -> np.ndarray:
        """Infer one code row while preserving the codec's symbol columns.

        Support sampling can remove every example carrying a particular code
        symbol.  The ensemble input boundary accepts only a contiguous label
        range, so the symbols still represented in the retained support are
        mapped locally to that range.  Their probabilities are then restored
        to the original codec columns; absent symbols receive zero mass.
        """
        symbols, remapped_targets = np.unique(encoded_targets, return_inverse=True)
        represented = self._infer_problem(
            support_x,
            np.asarray(remapped_targets, dtype=np.int64),
            query_x,
            int(symbols.size),
        )
        capacity = self.manifest.model.class_capacity
        symbol_probabilities = np.zeros((query_x.shape[0], capacity), dtype=np.float64)
        symbol_probabilities[:, np.asarray(symbols, dtype=np.int64)] = np.asarray(
            represented, dtype=np.float64
        )
        totals = symbol_probabilities.sum(axis=1, keepdims=True)
        if (
            not np.isfinite(symbol_probabilities).all()
            or np.any(symbol_probabilities < 0)
            or not np.isfinite(totals).all()
            or np.any(totals <= 0)
        ):
            raise RuntimeError("ECOC symbol probabilities are invalid")
        needs_normalization = np.abs(totals[:, 0] - 1.0) > 1e-7
        symbol_probabilities[needs_normalization] /= totals[needs_normalization]
        return symbol_probabilities

    def _finalize_probabilities(self, values: object, row_count: int) -> np.ndarray:
        probabilities = np.array(values, dtype=np.float64, order="C", copy=True)
        expected = (row_count, self.n_classes_)
        if probabilities.shape != expected:
            raise RuntimeError("model probabilities have an invalid shape")
        if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
            raise RuntimeError("model probabilities must be finite and non-negative")
        totals = probabilities.sum(axis=1, keepdims=True)
        if np.any(totals <= 0) or not np.isfinite(totals).all():
            raise RuntimeError("model probability rows must have positive sums")
        probabilities /= totals
        return np.ascontiguousarray(probabilities, dtype=np.float64)

    @staticmethod
    def _contains_missing(values: np.ndarray) -> bool:
        if values.dtype.kind in "fc":
            return bool(np.isnan(values).any())
        if values.dtype.kind in "mM":
            return bool(np.isnat(values).any())
        if values.dtype.kind != "O":
            return False
        for value in values:
            if value is None:
                return True
            try:
                unequal = value != value
                if isinstance(unequal, (bool, np.bool_)) and unequal:
                    return True
            except Exception:
                continue
        return False


class RegressionRecipe(_FittedRecipe):
    def _collapse_members(self, output: torch.Tensor, query_count: int) -> torch.Tensor:
        """Reduce each member's quantile bank to one point prediction per row."""
        expected = (
            self.manifest.runtime.ensemble_count,
            query_count,
            self.manifest.output_width,
        )
        if (
            not isinstance(output, torch.Tensor)
            or tuple(output.shape) != expected
            or not bool(torch.isfinite(output).all())
        ):
            raise RuntimeError("model returned invalid regression quantiles")
        assert self.manifest.regression is not None
        if self.manifest.regression.point_estimate == "trimmed":
            # Central 99.8% trapezoidal mean over the quantile function:
            #   [Q(.001)/2 + sum_{i=2..N-1} Q(.001i) + Q(.999)/2] / (N-1)
            # RMSE targets the conditional mean, which the median misses on
            # skewed targets; halving the endpoints keeps the extreme quantiles
            # from dominating. Sorting guards against tau-crossing.
            quantiles = torch.sort(output.float(), dim=-1).values
            count = quantiles.shape[-1]
            return (
                0.5 * quantiles[..., 0]
                + quantiles[..., 1:-1].sum(dim=-1)
                + 0.5 * quantiles[..., -1]
            ) / (count - 1)
        median_index = self.manifest.regression.quantile_count // 2
        # Slice before widening so the unused 998 quantiles are not copied to
        # float32 after the memory-planned model execution has completed.
        return output[..., median_index].float()

    def _member_points(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        query_x: torch.Tensor,
        *,
        n_svd: int,
        seed: int,
    ) -> torch.Tensor:
        """Run one ensemble forward, returning (members, rows) point predictions.

        The plan is rebuilt identically for weight fitting and for prediction:
        member m must denote the same preprocessing rule in both, or a fitted
        weight lands on a member it was never fitted against. Both ``n_svd`` and
        ``seed`` are settled by :meth:`fit` and carried in the fitted state, so a
        pass over a subset of the support cannot land in a different geometry.
        """
        plan = EnsemblePlan(
            members=self.manifest.runtime.ensemble_count,
            transforms=self.manifest.model.member_transforms,
            seed=seed,
            task="regression",
            n_svd=n_svd,
        )
        batch_xs, batch_y, batch_xq, _fitted_plan = build_ensemble_inputs(
            support_x, support_y, query_x, plan
        )
        self.model.eval()
        with torch.inference_mode():
            output = self._forward_chunked(batch_xs, batch_y, batch_xq, pass_key=(n_svd, seed))
        return self._collapse_members(output, query_x.shape[0])

    def _ensemble_passes(self, n_svd: int) -> tuple[tuple[int, int], ...]:
        """The ``(n_svd, seed)`` pairs whose members pool into one prediction.

        A split run pairs an un-augmented pass with an augmented one and leaves it
        to the weight fit to say how much the augmentation is worth, rather than
        the gate deciding all-or-nothing. The augmented half also gets its own
        seed, so the two halves differ by permutation as well as by augmentation
        and the fit arbitrates between genuinely distinct views. The split needs
        an augmentation to contrast against, so an exempted or disabled width
        collapses back to a single pass on the run's own seed.
        """
        assert self.manifest.regression is not None
        base_seed = self.manifest.runtime.seed
        if self.manifest.regression.svd_split and n_svd:
            return ((0, base_seed), (n_svd, _SVD_SPLIT_SEED))
        return ((n_svd, base_seed),)

    def _pooled_member_points(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        query_x: torch.Tensor,
        passes: tuple[tuple[int, int], ...],
    ) -> torch.Tensor:
        """Concatenate every pass's members along the member axis."""
        return torch.cat(
            [
                self._member_points(
                    support_x, support_y, query_x, n_svd=n_svd, seed=seed
                )
                for n_svd, seed in passes
            ],
            dim=0,
        )

    def _nnls_member_weights(
        self,
        support_x: np.ndarray,
        support_y: np.ndarray,
        targets: np.ndarray,
        *,
        center: float,
        scale: float,
        passes: tuple[tuple[int, int], ...],
    ) -> np.ndarray | None:
        """Weight members by their accuracy on a held-out slice of the support.

        The split is taken over the in-context support rows: the held-out rows
        are withheld from the conditioning set and predicted from the rest, so
        the fit measures each member on rows it did not see.

        Returns ``None`` when the split is too small to trust, which leaves
        prediction on the uniform mean.
        """
        assert self.manifest.regression is not None
        regression = self.manifest.regression
        rows = support_x.shape[0]
        held_out = int(regression.nnls_validation_fraction * rows)
        if held_out < regression.nnls_min_validation_rows:
            _logger.warning(
                "support of %d rows yields %d validation rows, fewer than "
                "nnls_min_validation_rows=%d; aggregating ensemble members with "
                "uniform weights instead",
                rows,
                held_out,
                regression.nnls_min_validation_rows,
            )
            return None
        order = np.random.RandomState(_VALIDATION_SPLIT_SEED).permutation(rows)
        validation, fitting = order[:held_out], order[held_out:]
        points = self._pooled_member_points(
            torch.as_tensor(
                support_x[fitting], dtype=torch.float32, device=self.device
            ),
            torch.as_tensor(
                support_y[fitting], dtype=torch.float32, device=self.device
            ),
            torch.as_tensor(
                support_x[validation], dtype=torch.float32, device=self.device
            ),
            passes,
        )
        # NNLS fits on the original target scale, matching the de-normalized
        # predictions that prediction ultimately combines.
        return fit_member_weights(
            (points.float() * scale + center).cpu().numpy(),
            targets[validation],
            shrinkage=regression.nnls_shrinkage,
        )

    def fit(self, features: np.ndarray, targets: np.ndarray) -> "RegressionRecipe":
        if not isinstance(features, np.ndarray):
            raise TypeError("features must be a NumPy array")
        if not isinstance(targets, np.ndarray):
            raise TypeError("targets must be a NumPy array")
        if features.ndim != 2 or targets.ndim != 1:
            raise ValueError("features must be rank two and targets rank one")
        if features.shape[0] == 0 or features.shape[0] != targets.shape[0]:
            raise ValueError("training rows must be nonempty and aligned")
        if not np.issubdtype(targets.dtype, np.number) or np.issubdtype(
            targets.dtype, np.complexfloating
        ):
            raise TypeError("targets must have a real numeric dtype")
        y = np.asarray(targets, dtype=np.float64)
        if not np.isfinite(y).all():
            raise ValueError("targets must be finite")
        limit = self.manifest.runtime.feature_limit
        columns = np.arange(features.shape[1], dtype=np.int64)
        if columns.size > limit:
            numeric = np.asarray(features, dtype=np.float64).copy()
            numeric[np.isnan(numeric)] = np.take(
                np.nanmean(numeric, axis=0), np.where(np.isnan(numeric))[1]
            )
            numeric = np.nan_to_num(numeric)
            scores, _ = f_regression(numeric, y, force_finite=True)
            columns = np.sort(
                np.argsort(np.nan_to_num(scores), kind="stable")[-limit:]
            ).astype(np.int64)
        preprocessor = TabPreprocessor(
            limit, gaussianize=False, feature_count_rescale=False, fixed_columns=columns
        )
        prepared = preprocessor.fit_transform(features, np.arange(features.shape[0]))
        row_limit = self.manifest.runtime.support_row_limit
        if y.size > row_limit:
            chosen = np.random.default_rng(self.manifest.runtime.seed).choice(
                y.size, row_limit, replace=False
            )
        else:
            chosen = np.arange(y.size)
        selected_y = torch.as_tensor(y[chosen], dtype=torch.float32)
        center_tensor = selected_y.mean()
        scale_tensor = (
            selected_y.std(correction=1)
            if selected_y.numel() > 1
            else selected_y.new_zeros(())
        )
        center = float(center_tensor)
        scale = float(scale_tensor)
        transformed = (selected_y - center_tensor) / (scale_tensor + 1e-8)
        support_x = np.array(prepared.values[chosen], copy=True)
        support_y = transformed.numpy().copy()
        assert self.manifest.regression is not None
        # Settle the augmentation once, against the whole support. Every later
        # ensemble build reuses the width rather than re-deriving the exemption
        # from the rows it happens to be handed.
        n_svd = self.manifest.regression.n_svd
        if n_svd and self.manifest.regression.svd_gate:
            categorical, _numeric = _classify_columns(torch.from_numpy(support_x))
            if not _svd_applies(
                support_x.shape[0], support_x.shape[1], bool(categorical)
            ):
                n_svd = 0
        passes = self._ensemble_passes(n_svd)
        # Fit the weights here rather than at prediction: the split needs only the
        # support, so paying the extra forward once keeps predict single-pass.
        weights = None
        policy = self.manifest.model.postprocessing
        custom_pool = policy and (policy.member_reducer is not None or policy.trim_fraction)
        if self.manifest.regression.member_weighting == "nnls" and not custom_pool:
            weights = self._nnls_member_weights(
                support_x,
                support_y,
                y[chosen],
                center=center,
                scale=scale,
                passes=passes,
            )
        self._fitted_state = {
            "preprocessor": preprocessor,
            "n_features": features.shape[1],
            "support_x": support_x,
            "support_y": support_y,
            "center": center,
            "scale": scale,
            "n_svd": n_svd,
            "passes": passes,
            "member_weights": weights,
        }
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        state = self._state()
        if not isinstance(features, np.ndarray):
            raise TypeError("features must be a NumPy array")
        if features.ndim != 2 or features.shape[1] != state["n_features"]:
            raise ValueError("query features have an invalid shape")
        query = state["preprocessor"].transform(features).values
        if query.shape[0] == 0:
            return np.empty(0, dtype=np.float64)

        member_predictions = self._pooled_member_points(
            torch.as_tensor(
                state["support_x"], dtype=torch.float32, device=self.device
            ),
            torch.as_tensor(
                state["support_y"], dtype=torch.float32, device=self.device
            ),
            torch.as_tensor(query, dtype=torch.float32, device=self.device),
            state["passes"],
        )
        member_predictions = member_predictions * state["scale"] + state["center"]
        weights = state["member_weights"]
        if weights is None:
            policy = self.manifest.model.postprocessing
            combined = mean_members(
                member_predictions,
                policy.trim_fraction if policy else 0.0,
                reducer=policy.member_reducer if policy else None,
                kind="mean",
            )
        else:
            observe_members(member_predictions, "mean")
            blend = torch.as_tensor(
                weights,
                dtype=member_predictions.dtype,
                device=member_predictions.device,
            )
            combined = (blend.unsqueeze(1) * member_predictions).sum(dim=0)
        return np.array(combined.cpu().numpy(), dtype=np.float64, order="C", copy=True)
