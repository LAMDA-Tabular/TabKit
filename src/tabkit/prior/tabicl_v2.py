"""The optional TabICLv2 graph prior for online pretraining."""

import random
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch

from ..task import TabTask
from ._base import OnlinePrior, bounds


@dataclass(kw_only=True)
class TabICLV2Prior(OnlinePrior):
    """Stream CPU episodes from TabICLv2's graph_scm. Install tfmkit[tabicl-v2-prior].

    Defaults follow the first stage of TabICLv2 pretraining. A pair of row
    counts uses log-uniform sampling. A group shares its row count, split
    and requested feature count. The prior removes constant columns and
    samples the class budget per table from 2 through max_classes (default 10).
    For regression, omit max_classes. Each iterator replays its worker's seed.
    """

    num_columns: int | tuple[int, int] = (1, 100)
    max_classes: int | None = None
    group_size: int = 4
    filter_unpredictable_graphs: bool = True
    filter_unpredictable_datasets: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.max_classes is not None:
            if self.task == "regression":
                raise ValueError("max_classes only applies to classification")
            if type(self.max_classes) is not int or self.max_classes < 2:
                raise ValueError("max_classes must be an integer >= 2")

    def default_processor(self):
        from ..processing import TabProcessor

        return TabProcessor(
            categorical_encoding="preserve", feature_scaling="standard", clip=100.0,
            missing="preserve", target_min_scale=1e-6,
        )

    def build_generator(self):
        """Build a fresh TabICL PriorDataset. Overrides must provide get_batch()."""
        # Importing the upstream package also installs a global warning filter.
        with _preserve_rng():
            try:
                from tabicl.prior import PriorDataset
                from tabicl.prior.graph_lib._config import PriorConfig
            except ImportError as exc:
                raise ImportError("Install 'tfmkit[tabicl-v2-prior]' to use TabICLV2Prior") from exc

            rows, max_rows = bounds(self.num_rows)
            columns, max_columns = bounds(self.num_columns)
            low, high = bounds(self.support_fraction)
            return PriorDataset(
                prior_type="graph_scm",
                config=PriorConfig(
                    filter_unpredictable_graphs=self.filter_unpredictable_graphs,
                    filter_unpredictable_datasets=self.filter_unpredictable_datasets,
                ),
                regression=self.task == "regression",
                batch_size=self.group_size,
                batch_size_per_gp=self.group_size,
                seq_len_per_gp=True,
                min_seq_len=rows if rows != max_rows else None,
                max_seq_len=max_rows,
                log_seq_len=rows != max_rows,
                min_features=columns,
                max_features=max_columns,
                max_classes=self.max_classes or 10,
                min_train_size=low,
                max_train_size=high,
                device="cpu",
                n_jobs=1,
            )

    def raw_tasks(self) -> Iterator[TabTask]:
        return _tasks(self.build_generator(), self.worker_seed)


def _rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def _set_rng_state(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


@contextmanager
def _preserve_rng():
    state = _rng_state()
    with warnings.catch_warnings():
        # Match tabicl.prior's filter locally, including on subsequent imports.
        warnings.filterwarnings(
            "ignore", message="The PyTorch API of nested tensors is in prototype stage"
        )
        try:
            yield
        finally:
            _set_rng_state(state)


def _tasks(dataset, seed):
    # Upstream samples from process-wide RNGs. Swap only for get_batch so
    # dropout and other consumers between yields keep their own RNG streams.
    state = (
        random.Random(seed).getstate(),
        np.random.RandomState(seed % 2**32).get_state(),
        torch.Generator().manual_seed(seed).get_state(),
    )
    while True:
        with _preserve_rng():
            _set_rng_state(state)
            features, targets, widths, lengths, splits = dataset.get_batch()
            state = _rng_state()
        for i, (width, rows, split) in enumerate(zip(widths, lengths, splits, strict=True)):
            x = features[i][:rows, :width]
            y = targets[i][:rows]
            split = int(split)
            yield TabTask(x[:split], y[:split], x[split:], y_query=y[split:])
