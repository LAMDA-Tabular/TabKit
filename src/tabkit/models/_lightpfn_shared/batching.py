"""Execution limits for the two LightPFN generations' encoded member views."""

import torch

from ...batching import ServingBatchSizing, request_batch_rows, transformer_chunk_cells
from ...modeling_outputs import fitted_tensor_output
from ..lightpfn.device import kind
from .regression import TAUS


GPU_CHUNK_CELLS = 1 << 20


def cell_chunk_size(setting, device, model):
    """Size the automatic cell tile independently of ensemble and query batching."""
    if setting != "auto":
        return setting
    if kind(device) == "cpu":
        return 1024 * torch.get_num_threads()
    if kind(device) == "cuda":
        return transformer_chunk_cells(torch.device(device), model.cfg.col_dim, GPU_CHUNK_CELLS)
    return GPU_CHUNK_CELLS


def release_members(rows, columns, members):
    # The release may split the ensemble further by feature width or target view.
    return members


def serving_batch_sizing(head, shape, classes, device, *, joint_targets=False):
    rows, columns = shape
    cfg = head.network.cfg
    # LightPFN's dynamic GPU group estimate: cell embeddings and row/ICL scratch.
    work_per_row = 4 * columns * cfg.col_dim + 12 * cfg.icl_dim
    outputs = classes if head.task == "classification" else len(TAUS)
    members = head.config.num_estimators
    return ServingBatchSizing(
        fit_per_member=max(1, rows * work_per_row),
        query_per_member_row=work_per_row,
        query_output_per_row=8 * max(1, outputs) * members,
        minimum_group_size=members if joint_targets and head.task == "regression" else 1,
    )


class LightPFNQueryMixin:
    """Replay fixed groups over a window, keeping the release's inner row loops."""

    @property
    def supports_query_windows(self):
        return self.max_query_group_size is not None

    def query_window_options(self, frame):
        model = self.fitted.model
        width = len(model.classes_) if model.head.task == "classification" else len(TAUS)
        # Encoded queries, transformed views and unpooled logits or quantiles.
        return dict(
            bytes_per_row=8 * (2 * frame.shape[1] + len(self.member_features) * width),
            device=model.head.device,
        )

    def _run(self, frame, point, options):
        return self.fitted.predict_point(frame) if point else self.fitted.predict(frame, **options)

    def predict(self, frame, **options):
        return self.map_query_windows(frame, self._run, point=False, options=options)

    def predict_point(self, frame):
        return self.map_query_windows(frame, self._run, point=True, options={})

    def predict_tensor(self, frame):
        size = request_batch_rows()
        if size is None or len(frame) <= size:
            return self._predict_tensor(frame)
        with self.replay_windows(
            len(frame), size, member_first=True, **self.query_window_options(frame)
        ) as windows:
            outputs = [self._predict_tensor(frame[window.span]) for window in windows]
        return fitted_tensor_output(torch.cat([o.scores for o in outputs]), outputs[0].classes)
