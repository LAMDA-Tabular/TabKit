"""Convert aligned tables with the fitted category vocabulary."""

import numpy as np
import pandas as pd

from ...estimator import NativeTabEstimator
from ...preprocessing.columns import column_series
from ...tab_tensor import TabTensor


def frame_matrix(frame, categories):
    """Use support vocabularies and encode missing or unseen categories as -1."""
    if isinstance(frame, TabTensor):
        encoded = frame.with_category_codes(categories)
        if encoded.is_numerical:
            return encoded.numeric_array().astype(np.float64, copy=False)
    columns = []
    for column in frame.columns:
        series = column_series(frame, column)
        if column in categories:
            columns.append(categories[column].get_indexer(series).astype(np.float64))
        else:
            columns.append(
                pd.to_numeric(series, errors="coerce").to_numpy(
                    dtype=np.float64, na_value=np.nan
                )
            )
    if not columns:
        raise ValueError("TabDPT needs at least one feature column")
    return np.column_stack(columns)


class NativeTabDPTEstimator(NativeTabEstimator):
    extra = "tabdpt-native"
    context_keys = (
        "clip_sigma",
        "context_size",
        "temperature",
        "use_flash",
        "inf_batch_size",
        "context_reduction",
    )
