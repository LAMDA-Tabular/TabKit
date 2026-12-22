"""Feature encoding and query-dependent column masks for Xiaomi-TabLDM."""

import numpy as np

from ...preprocessing.sklearn import TransformToNumerical
from ...tab_tensor import TabTensor
from .._tabicl_shared.processing import TabICLContext


class TabLDMContext(TabICLContext):
    @property
    def keep_support_for_query_mask(self):
        return self.task == "classification" and self.owner.config.preprocessing is None

    def make_encoder(self):
        if self.owner.config.preprocessing is None:
            return TransformToNumerical(numeric_first=True, keep_empty_features=False)
        return super().make_encoder()

    def query_feature_mask(self, frame):
        # Plain upstream classification removes columns missing across this entire query table.
        if self.keep_support_for_query_mask:
            if isinstance(frame, TabTensor):
                missing = frame.all_missing_columns()
            elif isinstance(frame, np.ndarray):
                missing = np.isnan(frame).all(axis=0)
            else:
                missing = frame.isna().all(axis=0).to_numpy()
            if missing.any():
                return missing
        return None
