import math

import numpy as np
import torch
from sklearn.base import RegressorMixin

from ..._tabdpt_shared.ensemble import ensemble_regression
from ..._tabdpt_shared.utils import generate_random_permutation, pad_x, normalize_data
from ..._tabdpt_shared.v2_table import TabDPTEstimator


class TabDPTRegressor(TabDPTEstimator, RegressorMixin):
    mode = "reg"

    def _expectation_from_regression_logits(self, reg_logits: torch.Tensor) -> torch.Tensor:
        edges = torch.linspace(
            self.model.regression_bin_min,
            self.model.regression_bin_max,
            self.model.regression_bin_count + 1,
            device=reg_logits.device,
            dtype=reg_logits.dtype
        )
        bin_centres = 0.5 * (edges[:-1] + edges[1:])
        weights = torch.softmax(reg_logits.float(), dim=-1)
        return (weights * bin_centres).sum(dim=-1)

    @torch.inference_mode()
    def _predict(
        self,
        X: np.ndarray,
        context_size: int | None = None,
        batch_size: int | None = None,
        seed: int | None = None
    ):
        train_x, train_y, test_x, query, _ = self._prepare_prediction(X, seed=seed)

        if context_size is None:
            context_size = np.inf

        if batch_size is None:
            if self.device == "cpu":
                batch_size = 4096
            else:
                batch_size = 128*1024

        if seed is not None:
            feat_perm = generate_random_permutation(train_x.shape[1], seed)
            train_x = train_x[:, feat_perm]
            test_x = test_x[:, feat_perm]

        train_y, mean_y, std_y = normalize_data(train_y, return_mean_std=True)

        pred_list = []
        if self._uses_stacked_context(context_size):
            X_ctx, y_ctx = self._prepare_stacked_context(train_x, train_y, query, context_size, seed)
            X_test = pad_x(test_x[None, :, :], self.max_features).to(self.device)

            for b in range(math.ceil(len(query) / batch_size)):
                start = b * batch_size
                end = min(len(query), (b + 1) * batch_size)

                pred = self._forward_network(
                    x_src=torch.cat([X_ctx, X_test[:, start:end]], dim=1),
                    y_src=y_ctx,
                    is_cls=False,
                )
                y_hat = self._expectation_from_regression_logits(
                    pred.squeeze(1)[:, self.max_num_classes:].float()
                )
                pred_list.append(y_hat * std_y + mean_y)
        else:
            for b in range(math.ceil(len(query) / batch_size)):
                start = b * batch_size
                end = min(len(query), (b + 1) * batch_size)

                indices_nni = self._get_context_indices(
                    query[start:end], context_size=context_size, seed=seed
                )
                X_nni = train_x[torch.tensor(indices_nni)]
                y_nni = train_y[torch.tensor(indices_nni)]

                X_nni, y_nni = (
                    pad_x(torch.Tensor(X_nni), self.max_features).to(self.device),
                    torch.Tensor(y_nni).to(self.device),
                )
                X_eval = test_x[start:end]
                X_eval = pad_x(X_eval.unsqueeze(1), self.max_features).to(self.device)
                pred = self._forward_network(
                    x_src=torch.cat([X_nni, X_eval], dim=1),
                    y_src=y_nni,
                    is_cls=False,
                )
                y_hat = self._expectation_from_regression_logits(pred.squeeze(0)[:, self.max_num_classes:].float())
                pred_list.append(y_hat * std_y + mean_y)

        return torch.cat(pred_list).detach().cpu().numpy()

    def predict(
            self,
            X: np.ndarray,
            n_ensembles: int = 8,
            context_size: int | None = None,
            batch_size: int | None = None,
            seed: int | None = None,
        ):
        return ensemble_regression(
            self, X, n_ensembles, seed, context_size=context_size, batch_size=batch_size
        )
