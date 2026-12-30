"""Categorical encoding, fingerprints and feature shuffling for TabPFN-3.5 members."""

import numpy as np
import torch

from ...preprocessing.numerical import fit_column_transform, transform_columns

from .._tabpfn_shared.fingerprints import fingerprints
from .._tabpfn_shared.model_input import copy_rows
from .._tabpfn_shared.official_recipe.members import Member
from .._tabpfn_shared.v2_preprocessing.pipeline_interface import SharedColumnsTable
from .._tabpfn_shared.official_recipe.numerics import TorchSoftClipOutliers


__all__ = ["TabPFNV35Member"]


class TabPFNV35Member(Member):
    def column_layout(self, x, kept, categorical, numeric):
        return categorical + numeric, categorical

    def tensors(self, query, device, config):
        values, numerical, _ = self._assemble(query, device, config, with_support=True)
        if config["OUTLIER_REMOVAL_STD"] is not None and numerical:
            values[:, numerical] = TorchSoftClipOutliers(config["OUTLIER_REMOVAL_STD"])(
                values[:, numerical], self.x.shape[0]
            )
        return values, torch.as_tensor(self.y, dtype=torch.float32, device=device)

    def cache_inputs(self, device, config):
        self.support_shape = self.x.shape
        values, numerical, stats = self._assemble(None, device, config, with_support=True)
        bounds = None
        if config["OUTLIER_REMOVAL_STD"] is not None and numerical:
            clip = TorchSoftClipOutliers(config["OUTLIER_REMOVAL_STD"])
            features = values[:, numerical]
            bounds = clip.fit(features)
            values[:, numerical] = clip.transform(features, bounds)
        y = torch.as_tensor(self.y, dtype=torch.float32, device=device)
        return values, y, (stats, bounds) if stats is not None else bounds

    def query_tensor(self, query, device, config, bounds):
        stats = None
        if self.view.get("name", "none") not in ("none", "identity"):
            stats, bounds = bounds
        values, numerical, _ = self._assemble(query, device, config, with_support=False, stats=stats)
        if bounds is not None:
            clip = TorchSoftClipOutliers(config["OUTLIER_REMOVAL_STD"])
            values[:, numerical] = clip.transform(values[:, numerical], bounds)
        return values

    def _assemble(self, query, device, config, *, with_support, stats=None):
        n, width = self.x.shape if with_support else self.support_shape
        train = self.x if with_support else None
        test = None if query is None else self.transform(query)
        count = n if with_support else 0
        add_hash = config["FINGERPRINT_FEATURE"]
        size = width + int(add_hash)
        order = (
            np.arange(size)
            if config.get("FEATURE_SHIFT_METHOD", "shuffle") is None
            else np.random.default_rng(self.seed).permutation(size)
        )
        values = torch.empty((count + (0 if test is None else len(test)), len(order)),
                             dtype=torch.float32, device=device)
        # Gather into final shuffled order. The fingerprint hashes the unshuffled
        # float32 rows on the host, where the original table already lives.
        split = int(np.flatnonzero(order == width)[0]) if add_hash else len(order)
        for source, dest, support in (
            (train, values[:count], True),
            (test, values[count:], False),
        ):
            if source is None:
                continue
            if not isinstance(source, SharedColumnsTable):
                source = SharedColumnsTable.of(source)
            if split:
                copy_rows(source[:, order[:split]], dest[:, :split])
            if add_hash:
                hashes = fingerprints(
                    source, n * width, support=support, dtype=np.float32
                )
                dest[:, split].copy_(torch.from_numpy(hashes))
                if split + 1 < len(order):
                    copy_rows(source[:, order[split + 1 :]], dest[:, split + 1 :])
        numerical = np.flatnonzero(order >= len(self.mappings)).tolist()
        method = self.view.get("name", "none")
        if method not in ("none", "identity"):
            # The fingerprint and categorical codes keep their original meanings.
            cols = [i for i in numerical if order[i] < width]
            if cols:
                block = values[:, cols]
                if with_support:
                    stats = fit_column_transform(block[:n], method)
                values[:, cols] = transform_columns(block, method, stats)
            else:
                stats = ()
        return values, numerical, stats
