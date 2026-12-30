"""Member-specific table transforms from the TabPFN-3 release checkpoints."""

import numpy as np
import torch

from ...inference.threads import bounded_jobs
from ...preprocessing.numerical import fit_column_transform, transform_columns
from ...preprocessing.column_ops import gather_columns
from .._tabpfn_shared.fingerprints import fingerprints
from .._tabpfn_shared.model_input import member_input
from .._tabpfn_shared.official_recipe.members import Member
from .._tabpfn_shared.official_recipe.numerics import (
    TorchSoftClipOutliers,
    _draw_balanced_from_pool,
    _subsample_features_balanced,
)
from .quantile import TorchQuantileTransformer
from .squashing import TorchSquashingScaler
from .svd import TorchSafeStandardScaler, TorchTruncatedSVD


class TabPFNV3Member(Member):
    @staticmethod
    def _rank_features(shape, min_width, config):
        rows, columns = shape
        return (
            rows > 100_000
            and min_width < columns
            and config["FEATURE_SUBSAMPLING_IMPORTANCE_TOP_K_COUNT"] < columns
        )

    @classmethod
    def use_float32(cls, shape, config):
        min_width = min(
            view["max_features_per_estimator"]
            for view in config["PREPROCESS_TRANSFORMS"]
        )
        return not cls._rank_features(shape, min_width, config)

    @classmethod
    def subsample_columns(cls, widths, x, y, categorical, task, config, rng):
        columns = x.shape[1]
        top = config["FEATURE_SUBSAMPLING_IMPORTANCE_TOP_K_COUNT"]
        if not cls._rank_features(x.shape, min(widths), config):
            return _subsample_features_balanced(widths, columns, rng)
        # On large, wide tables the release includes the top gain-ranked features
        # in every member, balancing coverage of the remaining columns.
        from lightgbm import LGBMClassifier, LGBMRegressor
        from sklearn.model_selection import train_test_split

        estimator = LGBMClassifier if task == "multiclass" else LGBMRegressor
        indices, _ = train_test_split(
            np.arange(len(x)),
            train_size=100_000,
            stratify=y if task == "multiclass" else None,
            random_state=int(rng.integers(np.iinfo(np.int32).max)),
        )
        model = estimator(
            importance_type="gain",
            n_estimators=50,
            n_jobs=bounded_jobs(-1),
            verbose=-1,
            random_state=int(rng.integers(np.iinfo(np.int32).max)),
        )
        model.fit(x[indices], y[indices], categorical_feature=categorical or "auto")
        rank = np.argsort(model.feature_importances_)[::-1]
        subsets, pool = [], []
        for width in widths:
            if width >= columns:
                subsets.append(None)
            elif width <= top:
                subsets.append(np.sort(rank[:width]))
            else:
                slots, pool = _draw_balanced_from_pool(
                    pool, width - top, columns - top, rng
                )
                subsets.append(np.sort(np.concatenate((rank[:top], rank[top:][slots]))))
        return subsets

    def column_layout(self, x, kept, categorical, numeric):
        append = self.view["append_original"]
        if append == "auto":
            append = (
                len(kept) < 500
                and len(kept) <= self.view["max_features_per_estimator"] / 2
            )
        if self.view["categorical_name"] == "numeric":
            columns = (list(kept) if append else []) + categorical + numeric
            self.transform_indices = list(
                range(len(kept) if append else 0, len(columns))
            )
            return columns, []
        if self.view["categorical_name"] == "ordinal_very_common_categories_shuffled":
            common = []
            for i in categorical:
                _, counts = np.unique(x[:, i], return_counts=True)
                if counts.min() >= 10 and len(counts) < len(x) // 10:
                    common.append(i)
            columns = common + [i for i in categorical if i not in common] + numeric
            self.transform_indices = list(range(len(categorical), len(columns)))
            return columns, common
        raise ValueError(
            f"Unsupported TabPFN-3 categorical transform {self.view['categorical_name']!r}"
        )

    def tensors(self, query, device, config):
        n = len(self.x)
        values = member_input(
            self.x, None if query is None else self.transform(query), device
        )
        method = self.view["name"]
        if method == "quantile_uni":
            transform = TorchQuantileTransformer(
                n_quantiles=max(n // 5, 2), output_distribution="uniform"
            )
        elif method == "squashing_scaler_default":
            transform = TorchSquashingScaler()
        else:
            transform = None
        # Both transforms fit one independent distribution per column.
        width = max(1, (1 << 26) // (len(values) * values.element_size()))
        for start in range(0, len(self.transform_indices), width):
            indices = self.transform_indices[start : start + width]
            block = values[:, indices]
            if transform is not None:
                values[:, indices] = transform.transform(
                    block, fitted_cache=transform.fit(block[:n])
                )
            elif method not in ("identity", "none"):
                stats = fit_column_transform(block[:n], method)
                values[:, indices] = transform_columns(block, method, stats)
        width = values.shape[1]
        if (
            self.view["global_transformer_name"] == "svd_quarter_components"
            and width >= 2
        ):
            svd = TorchTruncatedSVD(
                n_components=max(1, min(n // 10 + 1, width // 4)),
                random_state=self.seed,
            )
            scaler = TorchSafeStandardScaler()
            scaled = scaler.transform(values, scaler.fit(values[:n]))
            projection = svd.transform(scaled, svd.fit(scaled[:n]))
            values = torch.cat((values, projection), dim=1)
        if config["FINGERPRINT_FEATURE"]:
            salt = n * values.shape[1]
            fp = np.concatenate(
                (
                    fingerprints(values[:n], salt, support=True),
                    fingerprints(values[n:], salt, support=False),
                )
            )
            values = torch.cat(
                (values, torch.as_tensor(fp, device=device)[:, None]), dim=1
            )
        order = (
            np.arange(values.shape[1])
            if config.get("FEATURE_SHIFT_METHOD", "shuffle") is None
            else np.random.default_rng(self.seed).permutation(values.shape[1])
        )
        values = gather_columns(values, order)
        numerical = np.flatnonzero(order >= len(self.mappings)).tolist()
        if config["OUTLIER_REMOVAL_STD"] is not None and numerical:
            values[:, numerical] = TorchSoftClipOutliers(config["OUTLIER_REMOVAL_STD"])(
                values[:, numerical], n
            )
        return values, torch.as_tensor(self.y, dtype=torch.float32, device=device)
